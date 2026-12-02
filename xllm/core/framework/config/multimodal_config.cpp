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

#include "core/framework/config/multimodal_config.h"

#include <glog/logging.h>

#include <limits>
#include <string>

#include "core/common/constants.h"
#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/service_config.h"

DEFINE_bool(use_ctc,
            false,
            "Enable the CTC head of audio models whose checkpoint ships "
            "one. The server renders the CTC chat-template region "
            "(context variable use_ctc, default off) only while this is "
            "on, so a client must not emit its own CTC segment.");

DEFINE_bool(enable_return_embedding_modality_tags,
            false,
            "For embedding (VLM) workers: append per-token modality tags to "
            "full multimodal embedding outputs.");

DEFINE_int32(limit_image_per_prompt,
             8,
             "Maximum number of image per prompt. Only applicable for "
             "multimodal models.");

DEFINE_string(mm_args,
              "{}",
              "Service-level processor overrides grouped by modality as JSON. "
              "Fields are interpreted by the selected native processor. "
              "Example: '{\"image\":{\"max_pixels\":1048576}}'");

DEFINE_int32(fps_min_frames,
             4,
             "Minimum number of frames sampled from a video when sampling "
             "with fps (qwen_omni_utils FPS_MIN_FRAMES). Only applicable for "
             "Qwen omni-series multimodal models.");

DEFINE_int32(fps_max_frames,
             768,
             "Maximum number of frames sampled from a video when sampling "
             "with fps (qwen_omni_utils FPS_MAX_FRAMES). Only applicable for "
             "Qwen omni-series multimodal models.");

DEFINE_int32(video_max_token_num,
             -1,
             "Per-frame token budget for video frames; the pixel budget is "
             "video_max_token_num * (patch_size * merge_size)^2. -1 uses "
             "video_max_pixels from the model configuration.");

DEFINE_int32(
    max_vit_attention_units_per_chunk,
    0,
    "Max complete spatial ViT attention units per encoder chunk for NPU "
    "Qwen2-VL, Qwen2.5-VL, Qwen3-VL and Qwen3.5 VL (dense and MoE). Each "
    "image is one unit; videos contribute their temporal grid units. Values "
    "<= 0 disable "
    "visual attention chunking.");

DEFINE_int64(max_encoder_cache_size,
             0,
             "Max gpu/npu memory size in MB for encoder cache per worker. "
             "Default is 0, which disables encoder cache.");

DEFINE_int64(max_processor_cache_items,
             256,
             "Maximum number of multimodal processor results cached on the "
             "master. Capacity is counted by item. "
             "Default is 256; set to 0 to disable processor cache.");

DEFINE_bool(enable_return_mm_full_embeddings,
            false,
            "return vit and sequence embeddings for vlm models");

DEFINE_string(mm_download_headers,
              "",
              "Service-level default HTTP headers for multimodal downloads, "
              "as a JSON object. Per-request headers take precedence. "
              "Example: '{\"Authorization\":\"Bearer xxx\"}'");

DEFINE_int32(mm_download_timeout_ms,
             2000,
             "Timeout in milliseconds for each multimodal HTTP download. "
             "Must be positive.");

DEFINE_bool(
    use_audio_in_video,
    false,
    "Whether to decode both audio and video when the input is a video.");

DEFINE_int32(audio_max_upload_file_mb,
             25,
             "Maximum accepted speech-to-text audio file size in MiB.");

DEFINE_int32(audio_max_decode_duration_s,
             600,
             "Maximum decoded speech-to-text audio duration in seconds. "
             "0 disables the limit.");

DEFINE_int32(video_decode_max_mib,
             1536,
             "Maximum retained sampled RGB storage per video in MiB.");

DEFINE_int32(video_decode_total_mib,
             2560,
             "Maximum retained sampled RGB storage per server process in MiB.");

DEFINE_bool(enable_mm_encoder_dp,
            false,
            "Enable encoder data parallelism for multi-modal models.");

DEFINE_int64(embedding_receive_pool_size,
             0,
             "Prefill receive pool capacity in MiB (1 MiB = 1048576 bytes); "
             "zero disables reception.");

DEFINE_int64(embedding_send_pool_size,
             4096,
             "Encoder rank 0 send pool capacity in MiB. "
             "Zero sizes the pool from the encoder device memory budget. "
             "Default is 4096 MiB.");

DEFINE_int64(embedding_delivery_max_inflight_deliveries,
             4096,
             "Maximum in-flight encoder deliveries from key reservation until "
             "delivery acknowledgement.");

DEFINE_int32(
    embedding_receive_timeout_ms,
    60000,
    "Prefill receive budget in ms for one remote embedding request, "
    "from Prepare until every item is readable. Prefill owns this "
    "deadline; the Service does not provide one. It covers encoder "
    "queueing plus encoding, so it must absorb the slowest modality "
    "the deployment serves (video encodes run far longer than images).");
DEFINE_int32(embedding_control_port,
             7778,
             "Port of the embedding control brpc server. Encoders receive "
             "Accept calls and Prefill instances receive Reports.");

namespace xllm {

void MultimodalConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(use_ctc);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_return_embedding_modality_tags);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(limit_image_per_prompt);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_args);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(fps_min_frames);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(fps_max_frames);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(video_max_token_num);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_vit_attention_units_per_chunk);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_encoder_cache_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_processor_cache_items);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_return_mm_full_embeddings);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_download_headers);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_download_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(use_audio_in_video);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(audio_max_upload_file_mb);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(audio_max_decode_duration_s);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(video_decode_max_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(video_decode_total_mib);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_receive_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_send_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_control_port);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_delivery_max_inflight_deliveries);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_receive_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_mm_encoder_dp);
}

void MultimodalConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(use_ctc);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_return_embedding_modality_tags);
  XLLM_CONFIG_ASSIGN_FROM_JSON(limit_image_per_prompt);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_args);
  XLLM_CONFIG_ASSIGN_FROM_JSON(fps_min_frames);
  XLLM_CONFIG_ASSIGN_FROM_JSON(fps_max_frames);
  XLLM_CONFIG_ASSIGN_FROM_JSON(video_max_token_num);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_vit_attention_units_per_chunk);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_encoder_cache_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_processor_cache_items);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_return_mm_full_embeddings);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_download_headers);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_download_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(use_audio_in_video);
  XLLM_CONFIG_ASSIGN_FROM_JSON(audio_max_upload_file_mb);
  XLLM_CONFIG_ASSIGN_FROM_JSON(audio_max_decode_duration_s);
  XLLM_CONFIG_ASSIGN_FROM_JSON(video_decode_max_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(video_decode_total_mib);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_receive_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_send_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_control_port);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_delivery_max_inflight_deliveries);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_receive_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_mm_encoder_dp);
}

void MultimodalConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const MultimodalConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_receive_pool_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_send_pool_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_control_port);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_delivery_max_inflight_deliveries);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_receive_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, use_ctc);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_return_embedding_modality_tags);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, limit_image_per_prompt);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, mm_args);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, fps_min_frames);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, fps_max_frames);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_max_token_num);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_vit_attention_units_per_chunk);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_encoder_cache_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_processor_cache_items);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_return_mm_full_embeddings);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_download_headers);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_download_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, use_audio_in_video);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, audio_max_upload_file_mb);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, audio_max_decode_duration_s);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_decode_max_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_decode_total_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_mm_encoder_dp);
}

MultimodalConfig& MultimodalConfig::get_instance() {
  static MultimodalConfig config;
  return config;
}

void MultimodalConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
  CHECK_GT(mm_download_timeout_ms(), 0);
  CHECK_GT(video_decode_max_mib(), 0);
  CHECK_GE(video_decode_total_mib(), video_decode_max_mib());
  processor_args_ = nlohmann::json::object();
  if (mm_args().empty()) {
    return;
  }
  processor_args_ = nlohmann::json::parse(mm_args(), nullptr, false);
  CHECK(!processor_args_.is_discarded()) << "mm_args must be valid JSON";
  CHECK(processor_args_.is_object())
      << "mm_args must be a JSON object, got " << processor_args_.type_name();
  for (const auto& [modality, values] : processor_args_.items()) {
    CHECK(modality == "image" || modality == "video" || modality == "audio")
        << "Unsupported mm_args modality: " << modality;
    CHECK(values.is_object()) << "mm_args." << modality << " must be an object";
  }
}

void MultimodalConfig::validate_embedding_pool_sizes(
    int64_t receive_mib,
    int64_t send_mib,
    int64_t encoder_cache_mib) {
  const auto validate_capacity = [](int64_t mib, const char* name) {
    constexpr int64_t kMaxCapacityMiB =
        std::numeric_limits<int64_t>::max() / kBytesPerMiB;
    CHECK_GE(mib, 0) << name << " must be >= 0";
    CHECK_LE(mib, kMaxCapacityMiB) << name << " exceeds int64 bytes";
  };
  validate_capacity(receive_mib, "embedding_receive_pool_size");
  validate_capacity(send_mib, "embedding_send_pool_size");
  validate_capacity(encoder_cache_mib, "max_encoder_cache_size");
}

void MultimodalConfig::validate() const {
  if (max_processor_cache_items() < 0) {
    LOG(FATAL) << "max_processor_cache_items must be >= 0.";
  }
  if (fps_min_frames() < 0) {
    LOG(FATAL) << "fps_min_frames must be >= 0.";
  }
  if (fps_max_frames() < 0) {
    LOG(FATAL) << "fps_max_frames must be >= 0.";
  }
  if (fps_max_frames() < fps_min_frames()) {
    LOG(FATAL) << "fps_max_frames must be greater than or equal to "
                  "fps_min_frames.";
  }
  if (video_max_token_num() == 0 || video_max_token_num() < -1) {
    LOG(FATAL) << "video_max_token_num must be -1 or greater than 0.";
  }
  if (audio_max_upload_file_mb() <= 0) {
    LOG(FATAL) << "audio_max_upload_file_mb must be positive.";
  }
  if (audio_max_decode_duration_s() < 0) {
    LOG(FATAL) << "audio_max_decode_duration_s must be >= 0 (0 disables the "
                  "limit).";
  }

  const DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  const bool is_encoder = disagg_pd_config.instance_role() == "ENCODER";
  const bool receives_embeddings = embedding_receive_pool_size() > 0;
  if (!is_encoder && !receives_embeddings) {
    return;
  }
  const int32_t control_port = embedding_control_port();
  CHECK(control_port > 0 && control_port <= 65535)
      << "embedding_control_port must be in [1, 65535]";
  const ServiceConfig& service_config = ServiceConfig::get_instance();
  CHECK_NE(control_port, service_config.port())
      << "embedding_control_port must differ from the API port";
  CHECK_NE(control_port, disagg_pd_config.transfer_listen_port())
      << "embedding_control_port must differ from transfer_listen_port";
  if (receives_embeddings && disagg_pd_config.enable_disagg_pd()) {
    CHECK_NE(control_port, disagg_pd_config.disagg_pd_port())
        << "embedding_control_port must differ from disagg_pd_port";
  }
  if (receives_embeddings ||
      DistributedConfig::get_instance().enable_service_routing()) {
    const std::string& host = service_config.host();
    CHECK(!host.empty() && host != "0.0.0.0" && host != "::" &&
          host != "[::]" && host != "*")
        << "Embedding control requires a dialable host. "
           "Set --host to an address reachable by peer instances.";
  }
}

const nlohmann::json& MultimodalConfig::processor_args(
    const std::string& modality) const {
  static const nlohmann::json kEmptyArgs = nlohmann::json::object();
  const auto found = processor_args_.find(modality);
  return found == processor_args_.end() ? kEmptyArgs : *found;
}

}  // namespace xllm
