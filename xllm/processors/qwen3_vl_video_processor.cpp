/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "processors/qwen3_vl_video_processor.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <tuple>

#include "processors/transforms.h"

namespace xllm {

namespace {

using Size = std::pair<int32_t, int32_t>;

std::optional<Size> smart_resize(int32_t num_frames,
                                 int32_t height,
                                 int32_t width,
                                 int32_t temporal_factor,
                                 int32_t factor,
                                 int32_t min_pixels,
                                 int32_t max_pixels,
                                 bool match_va) {
  if (height < factor || width < factor) {
    if (!match_va || height <= 0 || width <= 0) {
      LOG(ERROR) << "height:" << height << " or width:" << width
                 << " must be larger than factor:" << factor;
      return std::nullopt;
    }
    const double scale = static_cast<double>(factor) / std::min(height, width);
    height = static_cast<int32_t>(height * scale);
    width = static_cast<int32_t>(width * scale);
  }
  if (static_cast<double>(std::max(height, width)) / std::min(height, width) >
      200.0) {
    LOG(ERROR) << "Absolute aspect ratio must be smaller than 200, height: "
               << height << ", width: " << width;
    return std::nullopt;
  }

  int32_t h_bar =
      static_cast<int32_t>(std::rint(height / static_cast<double>(factor))) *
      factor;
  int32_t w_bar =
      static_cast<int32_t>(std::rint(width / static_cast<double>(factor))) *
      factor;
  const double temporal_grid =
      num_frames / static_cast<double>(temporal_factor);
  const int32_t t_bar =
      static_cast<int32_t>(match_va ? std::rint(temporal_grid)
                                    : std::ceil(temporal_grid)) *
      temporal_factor;

  const double thw_bar = static_cast<double>(t_bar) *
                         static_cast<double>(h_bar) *
                         static_cast<double>(w_bar);

  if (thw_bar > static_cast<double>(max_pixels)) {
    const double beta =
        std::sqrt((static_cast<double>(num_frames) * height * width) /
                  static_cast<double>(max_pixels));
    int32_t h_new = static_cast<int32_t>(std::floor(
                        height / beta / static_cast<double>(factor))) *
                    factor;
    int32_t w_new = static_cast<int32_t>(std::floor(
                        width / beta / static_cast<double>(factor))) *
                    factor;
    h_bar = std::max(factor, h_new);
    w_bar = std::max(factor, w_new);
  } else if (thw_bar < static_cast<double>(min_pixels)) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) /
                  (static_cast<double>(num_frames) * height * width));
    h_bar = static_cast<int32_t>(
                std::ceil(height * beta / static_cast<double>(factor))) *
            factor;
    w_bar = static_cast<int32_t>(
                std::ceil(width * beta / static_cast<double>(factor))) *
            factor;
  }

  return std::make_pair(h_bar, w_bar);
}

}  // namespace

Qwen3VLVideoProcessor::Qwen3VLVideoProcessor(const ModelArgs& args,
                                             const ProcessorConfig& config)
    : VideoProcessor(args),
      enable_sampled_decode_(config.value("video.enable_sampled_decode",
                                          args.model_type() == "qwen3_vl" &&
                                              args.hidden_size() == 5120 &&
                                              args.n_layers() == 64)) {
  image_mean_ = torch::tensor(args.mm_image_normalize_mean(),
                              torch::dtype(torch::kFloat32));
  image_std_ = torch::tensor(args.mm_image_normalize_std(),
                             torch::dtype(torch::kFloat32));
  patch_size_ = args.mm_image_patch_size();
  temporal_patch_size_ = args.mm_image_temporal_patch_size();
  merge_size_ = args.mm_image_merge_size();
  size_ = {{"longest_edge", 12845056}, {"shortest_edge", 3136}};
  match_hf_preprocessing_ = args.model_type() == "qwen4_exp";
  if (match_hf_preprocessing_) {
    CHECK_GT(args.mm_video_patch_size(), 0);
    CHECK_GT(args.mm_video_temporal_patch_size(), 0);
    CHECK_GT(args.mm_video_merge_size(), 0);
    CHECK_GT(args.mm_video_shortest_edge(), 0);
    CHECK_GE(args.mm_video_longest_edge(), args.mm_video_shortest_edge());
    size_ = {
        {"longest_edge", static_cast<int32_t>(args.mm_video_longest_edge())},
        {"shortest_edge", static_cast<int32_t>(args.mm_video_shortest_edge())}};
  } else if (enable_sampled_decode_) {
    size_ = {{"longest_edge",
              args.mm_video_longest_edge() > 0 ? args.mm_video_longest_edge()
                                               : 25165824},
             {"shortest_edge",
              args.mm_video_shortest_edge() > 0 ? args.mm_video_shortest_edge()
                                                : 4096}};
  }
  if (match_hf_preprocessing_ || enable_sampled_decode_) {
    if (args.mm_video_patch_size() > 0) {
      patch_size_ = args.mm_video_patch_size();
    }
    if (args.mm_video_temporal_patch_size() > 0) {
      temporal_patch_size_ = args.mm_video_temporal_patch_size();
    }
    if (args.mm_video_merge_size() > 0) {
      merge_size_ = args.mm_video_merge_size();
    }
    if (!args.mm_video_normalize_mean().empty()) {
      image_mean_ =
          torch::tensor(args.mm_video_normalize_mean(), torch::kFloat32);
    }
    if (!args.mm_video_normalize_std().empty()) {
      image_std_ =
          torch::tensor(args.mm_video_normalize_std(), torch::kFloat32);
    }
  }

  if (match_hf_preprocessing_ && do_normalize_) {
    CHECK_EQ(image_mean_.numel(), 3);
    CHECK_EQ(image_std_.numel(), 3);
  }
  if (do_rescale_ && do_normalize_) {
    image_mean_.mul_(1.0 / rescale_factor_);
    image_std_.mul_(1.0 / rescale_factor_);
    do_rescale_ = false;
  }
}

VideoFrameSelector Qwen3VLVideoProcessor::video_frame_selector() const {
  if (!enable_sampled_decode_ || !do_sample_frame_) {
    return {};
  }
  return {.select =
              [min_frames = min_frames_,
               max_frames = max_frames_](const VideoMetadata& metadata) {
                if (metadata.total_num_frames <= 0 || !(metadata.fps > 0.0)) {
                  return std::vector<int64_t>{};
                }
                const auto indices =
                    sample_frames(metadata, min_frames, max_frames, true);
                const int64_t* data = indices.data_ptr<int64_t>();
                return std::vector<int64_t>(data, data + indices.numel());
              },
          .apply_display_rotation = true,
          .match_opencv_rgb = true};
}

torch::Tensor Qwen3VLVideoProcessor::sample_frames(
    const VideoMetadata& metadata,
    int32_t min_frames,
    int32_t max_frames,
    bool match_va) {
  CHECK_GT(metadata.fps, 0.0) << "Video FPS is required to sample frames";
  const int32_t total_num_frames = metadata.total_num_frames;
  if (total_num_frames <= 0) {
    return torch::empty({0}, torch::kLong);
  }
  constexpr double kTargetFps = 2.0;
  const double target_count = total_num_frames / metadata.fps * kTargetFps;
  const int32_t num_frames =
      std::min(std::max(static_cast<int32_t>(std::min(
                            target_count, static_cast<double>(max_frames))),
                        min_frames),
               std::min(max_frames, total_num_frames));

  if (match_va) {
    std::vector<int64_t> indices(num_frames, 0);
    if (num_frames > 1) {
      const double stride =
          static_cast<double>(total_num_frames - 1) / (num_frames - 1);
      for (int32_t index = 0; index + 1 < num_frames; ++index) {
        indices[index] = static_cast<int64_t>(std::rint(index * stride));
      }
      indices.back() = total_num_frames - 1;
    }
    return torch::tensor(indices, torch::kLong);
  }

  auto lin = torch::linspace(0.0,
                             total_num_frames - 1,
                             num_frames,
                             torch::TensorOptions().dtype(torch::kFloat32));
  auto idx = torch::round(lin).to(torch::kLong);
  idx = torch::clamp(idx, 0, total_num_frames - 1);
  return idx;
}

bool Qwen3VLVideoProcessor::process(const torch::Tensor& origin_video,
                                    const VideoMetadata& metadata,
                                    MMDataItem& output_item) const {
  torch::Tensor pixel_values;
  torch::Tensor thw;
  VideoMetadata output_metadata = metadata;
  if (!process_video(origin_video, output_metadata, pixel_values, thw)) {
    return false;
  }

  double fps = output_metadata.sampled_fps > 0.0 ? output_metadata.sampled_fps
                                                 : output_metadata.fps;
  double seconds_per_grid = static_cast<double>(temporal_patch_size_) / fps;
  torch::Tensor second_per_grid_ts = torch::tensor(
      {seconds_per_grid}, torch::TensorOptions().dtype(torch::kFloat32));
  output_item = MMDataItem(MMType::VIDEO,
                           MMDict{{"pixel_values_videos", pixel_values},
                                  {"video_grid_thw", thw},
                                  {"second_per_grid_ts", second_per_grid_ts}},
                           output_metadata);
  return true;
}

bool Qwen3VLVideoProcessor::process_video(const torch::Tensor& origin_video,
                                          VideoMetadata& metadata,
                                          torch::Tensor& pixel_values,
                                          torch::Tensor& thw) const {
  if (origin_video.dim() != 4) {
    LOG(FATAL) << "video must be TCHW";
  }

  if (match_hf_preprocessing_ && !(metadata.fps > 0.0)) {
    metadata.fps = 24.0;
  }
  torch::Tensor indices;
  if (metadata.frames_preselected) {
    if (!metadata.frame_indices.defined() ||
        metadata.frame_indices.numel() != origin_video.size(0) ||
        origin_video.size(0) == 0) {
      return false;
    }
    indices = metadata.frame_indices;
  } else if (do_sample_frame_) {
    indices = sample_frames(metadata,
                            min_frames_,
                            max_frames_,
                            enable_sampled_decode_ || match_hf_preprocessing_);
  } else {
    indices = torch::arange(0,
                            static_cast<int64_t>(origin_video.size(0)),
                            torch::TensorOptions().dtype(torch::kLong));
  }

  auto video = metadata.frames_preselected
                   ? origin_video
                   : origin_video.index_select(/*dim=*/0, indices);
  int64_t sampled_total_frames = video.size(0);

  metadata.frame_indices = indices;
  metadata.timestamps.clear();
  metadata.timestamps.reserve(static_cast<size_t>(sampled_total_frames));
  double fps_for_ts = (metadata.fps > 0.0) ? metadata.fps : 24.0;
  for (int64_t i = 0; i < sampled_total_frames; ++i) {
    int64_t frame_idx = metadata.frame_indices[i].item<int64_t>();
    metadata.timestamps.push_back(static_cast<double>(frame_idx) / fps_for_ts);
  }

  if (metadata.total_num_frames > 0 && metadata.fps > 0.0) {
    metadata.sampled_fps = double(sampled_total_frames) /
                           double(metadata.total_num_frames) * metadata.fps;
  } else {
    metadata.sampled_fps = fps_for_ts;
  }

  auto shape = video.sizes();
  auto channel = shape[1];
  auto resized_height = shape[2];
  auto resized_width = shape[3];

  if (do_resize_) {
    if (match_hf_preprocessing_ && video.size(0) < temporal_patch_size_) {
      LOG(ERROR) << "Video needs at least " << temporal_patch_size_
                 << " frames";
      return false;
    }
    auto size = smart_resize(static_cast<int32_t>(video.size(0)),
                             static_cast<int32_t>(resized_height),
                             static_cast<int32_t>(resized_width),
                             temporal_patch_size_,
                             patch_size_ * merge_size_,
                             size_.at("shortest_edge"),
                             size_.at("longest_edge"),
                             enable_sampled_decode_ || match_hf_preprocessing_);
    if (!size) {
      return false;
    }
    std::tie(resized_height, resized_width) = *size;
  }

  auto out_video = video;
  if (do_resize_) {
    out_video = transforms::resize(
        out_video, {resized_height, resized_width}, resample_, true);
  }
  if (do_normalize_) {
    out_video = transforms::normalize(
        out_video, image_mean_, image_std_, output_dtype_);
  }
  if (do_rescale_) {
    out_video = transforms::rescale(out_video, rescale_factor_);
  }

  auto pad_t =
      (temporal_patch_size_ - (out_video.size(0) % temporal_patch_size_)) %
      temporal_patch_size_;
  if (pad_t != 0) {
    auto last = out_video.index({out_video.size(0) - 1})
                    .unsqueeze(0)
                    .repeat({pad_t, 1, 1, 1});
    out_video = torch::cat({out_video, last}, 0);
  }

  shape = out_video.sizes();
  auto grid_h = resized_height / patch_size_;
  auto grid_w = resized_width / patch_size_;
  auto grid_t = shape[0] / temporal_patch_size_;

  out_video = out_video.contiguous();

  auto patches = out_video.view({grid_t,
                                 temporal_patch_size_,
                                 channel,
                                 grid_h / merge_size_,
                                 merge_size_,
                                 patch_size_,
                                 grid_w / merge_size_,
                                 merge_size_,
                                 patch_size_});

  patches = patches.permute({0, 3, 6, 4, 7, 2, 1, 5, 8});
  patches = patches.reshape(
      {grid_t * grid_h * grid_w,
       channel * temporal_patch_size_ * patch_size_ * patch_size_});

  pixel_values = patches;
  thw = torch::tensor({grid_t, grid_h, grid_w}).clone().reshape({-1, 3});

  return true;
}

}  // namespace xllm
