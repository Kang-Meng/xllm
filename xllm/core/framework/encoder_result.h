/* Copyright 2026 The xLLM Authors.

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

#pragma once

#include <google/protobuf/repeated_field.h>
#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/common/types.h"
#include "core/framework/multimodal/mm_data_item.h"
#include "encoder.pb.h"

namespace xllm {

class EmbeddingTensorSpec final {
 public:
  std::vector<int64_t> shape;
  torch::ScalarType dtype = torch::ScalarType::Undefined;

  bool operator==(const EmbeddingTensorSpec&) const = default;

  std::optional<int64_t> nbytes() const { return nbytes(shape, dtype); }
  static std::optional<int64_t> nbytes(torch::IntArrayRef shape,
                                       torch::ScalarType dtype);
};

struct EmbeddingItemDescriptor {
  EmbeddingTensorSpec tensor;
  uint32_t mm_item_index = 0;
};

inline bool operator==(const EmbeddingItemDescriptor& left,
                       const EmbeddingItemDescriptor& right) {
  return left.mm_item_index == right.mm_item_index &&
         left.tensor == right.tensor;
}

struct EmbeddingReceiveSource {
  std::string endpoint;
  EmbeddingItemDescriptor item;
};

struct EncoderResult {
  Status status;
  EmbeddingTensorSpec tensor;
  std::optional<MMDataItem> mm_item;
};

void embedding_tensor_spec_to_proto(
    const EmbeddingTensorSpec& tensor,
    google::protobuf::RepeatedField<int64_t>* proto_shape,
    std::string* proto_datatype);
void proto_to_embedding_tensor_spec(
    const google::protobuf::RepeatedField<int64_t>& proto_shape,
    const std::string& proto_datatype,
    EmbeddingTensorSpec* tensor);

proto::EncoderStatusCode encoder_status_to_proto(const Status& status);
Status proto_to_encoder_status(proto::EncoderStatusCode code,
                               std::string message);

void encoder_result_to_proto(const EncoderResult& result,
                             proto::EncoderResponse* proto_result);
EncoderResult proto_to_encoder_result(
    const proto::EncoderResponse& proto_result);

}  // namespace xllm
