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

#include "core/framework/encoder_result.h"

#include <glog/logging.h>

#include <limits>
#include <utility>

#include "core/framework/multimodal/mm_batch_data.h"
#include "core/util/utils.h"

namespace xllm {

std::optional<int64_t> EmbeddingTensorSpec::nbytes(torch::IntArrayRef shape,
                                                   torch::ScalarType dtype) {
  if (static_cast<uint32_t>(dtype) >=
          static_cast<uint32_t>(torch::ScalarType::Undefined) ||
      shape.empty()) {
    return std::nullopt;
  }
  int64_t bytes = static_cast<int64_t>(torch::elementSize(dtype));
  for (const int64_t size : shape) {
    if (size <= 0 || size > std::numeric_limits<int64_t>::max() / bytes) {
      return std::nullopt;
    }
    bytes *= size;
  }
  return bytes;
}

void embedding_tensor_spec_to_proto(
    const EmbeddingTensorSpec& tensor,
    google::protobuf::RepeatedField<int64_t>* proto_shape,
    std::string* proto_datatype) {
  proto_shape->Assign(tensor.shape.begin(), tensor.shape.end());
  if (tensor.dtype == torch::ScalarType::Undefined) {
    proto_datatype->clear();
    return;
  }
  *proto_datatype = util::torch_datatype_to_proto(tensor.dtype);
}

void proto_to_embedding_tensor_spec(
    const google::protobuf::RepeatedField<int64_t>& proto_shape,
    const std::string& proto_datatype,
    EmbeddingTensorSpec* tensor) {
  tensor->dtype = util::datatype_proto_to_torch(proto_datatype);
  tensor->shape.assign(proto_shape.begin(), proto_shape.end());
}

proto::EncoderStatusCode encoder_status_to_proto(const Status& status) {
  switch (status.code()) {
    case StatusCode::OK:
      return proto::ENCODER_STATUS_CODE_OK;
    case StatusCode::INVALID_ARGUMENT:
      return proto::ENCODER_STATUS_CODE_INVALID;
    case StatusCode::RESOURCE_EXHAUSTED:
      return proto::ENCODER_STATUS_CODE_RESOURCE_EXHAUSTED;
    default:
      return proto::ENCODER_STATUS_CODE_ENCODING_FAILED;
  }
}

Status proto_to_encoder_status(proto::EncoderStatusCode code,
                               std::string message) {
  switch (code) {
    case proto::ENCODER_STATUS_CODE_OK:
      return {StatusCode::OK, std::move(message)};
    case proto::ENCODER_STATUS_CODE_INVALID:
      return {StatusCode::INVALID_ARGUMENT, std::move(message)};
    case proto::ENCODER_STATUS_CODE_RESOURCE_EXHAUSTED:
      return {StatusCode::RESOURCE_EXHAUSTED, std::move(message)};
    case proto::ENCODER_STATUS_CODE_ENCODING_FAILED:
      return {StatusCode::UNKNOWN, std::move(message)};
    default:
      return {StatusCode::INVALID_ARGUMENT,
              "invalid encoder status code: " +
                  std::to_string(static_cast<int32_t>(code))};
  }
}

void encoder_result_to_proto(const EncoderResult& result,
                             proto::EncoderResponse* proto_result) {
  proto_result->set_code(encoder_status_to_proto(result.status));
  proto_result->set_message(result.status.message());
  embedding_tensor_spec_to_proto(result.tensor,
                                 proto_result->mutable_shape(),
                                 proto_result->mutable_datatype());
  if (result.mm_item.has_value()) {
    CHECK(mmdata_item_to_proto(*result.mm_item,
                               proto_result->mutable_media_item(),
                               /*include_tensors=*/true));
  }
}

EncoderResult proto_to_encoder_result(
    const proto::EncoderResponse& proto_result) {
  EncoderResult result;
  result.status =
      proto_to_encoder_status(proto_result.code(), proto_result.message());
  if (result.status.ok()) {
    proto_to_embedding_tensor_spec(
        proto_result.shape(), proto_result.datatype(), &result.tensor);
  }
  if (proto_result.has_media_item()) {
    result.mm_item = proto_to_mmdata_item(proto_result.media_item());
  }
  return result;
}

}  // namespace xllm
