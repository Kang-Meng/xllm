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

#include "embedding_transfer.pb.h"

namespace xllm {

class Engine;

// Dedicated embedding control RPCs complete after the workers reply.
class EmbeddingControlService final : public proto::EmbeddingControlService {
 public:
  explicit EmbeddingControlService(Engine& engine) : engine_(engine) {}
  void NotifyEmbeddingTimeout(
      ::google::protobuf::RpcController* controller,
      const proto::NotifyEmbeddingTimeoutRequest* request,
      proto::NotifyEmbeddingTimeoutResponse* response,
      ::google::protobuf::Closure* done) override;
  void ReportEmbeddingDelivery(
      google::protobuf::RpcController* controller,
      const proto::ReportEmbeddingDeliveryRequest* request,
      proto::ReportEmbeddingDeliveryResponse* response,
      google::protobuf::Closure* done) override;
  void AcceptEmbeddingDelivery(
      google::protobuf::RpcController* controller,
      const proto::AcceptEmbeddingDeliveryRequest* request,
      proto::AcceptEmbeddingDeliveryResponse* response,
      google::protobuf::Closure* done) override;

 private:
  Engine& engine_;
};

}  // namespace xllm
