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

#pragma once
#include <chrono>
#include <memory>

#include "api_service/api_service_impl.h"
#include "api_service/call.h"
#include "api_service/non_stream_call.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/encoder_result.h"
#include "embedding.pb.h"
#include "encoder.pb.h"

namespace xllm {

using EmbeddingCall =
    NonStreamCall<proto::EmbeddingRequest, proto::EmbeddingResponse>;

// a class to handle completion requests
class EmbeddingServiceImpl final : public APIServiceImpl<EmbeddingCall> {
 public:
  EmbeddingServiceImpl(LLMMaster* master,
                       const std::vector<std::string>& models);

  // brpc call_data needs to use shared_ptr
  void process_async_impl(std::shared_ptr<EmbeddingCall> call) override;

 private:
  DISALLOW_COPY_AND_ASSIGN(EmbeddingServiceImpl);
  LLMMaster* master_ = nullptr;
};

class EncoderCall final
    : public NonStreamCall<proto::EncoderRequest, proto::EncoderResponse> {
 public:
  using NonStreamCall::NonStreamCall;
  bool is_disconnected() const override {
    return Clock::now() >= deadline_ || NonStreamCall::is_disconnected();
  }

 private:
  using Clock = std::chrono::steady_clock;
  Clock::time_point request_deadline() const;
  const Clock::time_point deadline_ = request_deadline();
};

using MMEmbeddingCall =
    NonStreamCall<proto::MMEmbeddingRequest, proto::EmbeddingResponse>;
class MMEmbeddingServiceImpl final : public APIServiceImpl<MMEmbeddingCall> {
 public:
  MMEmbeddingServiceImpl(VLMMaster* master,
                         const std::vector<std::string>& models);
  // brpc call_data needs to use shared_ptr
  void process_async_impl(std::shared_ptr<MMEmbeddingCall> call) override;
  void process_async_impl(std::shared_ptr<EncoderCall> call);

 private:
  DISALLOW_COPY_AND_ASSIGN(MMEmbeddingServiceImpl);
  VLMMaster* master_ = nullptr;
};

}  // namespace xllm
