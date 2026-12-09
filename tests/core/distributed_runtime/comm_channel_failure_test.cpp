/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <brpc/closure_guard.h>
#include <brpc/details/controller_private_accessor.h>
#include <brpc/policy/baidu_rpc_protocol.h>
#include <brpc/server.h>
#include <brpc/span.h>
#include <bthread/bthread.h>
#include <butil/time.h>
#include <gflags/gflags.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>

#include "core/common/health_check_manager.h"
#include "core/distributed_runtime/comm_channel.h"
#include "core/distributed_runtime/dit_rpc_body_limit.h"
#include "core/distributed_runtime/shm_channel.h"
#include "core/distributed_runtime/worker_service.h"
#include "core/framework/config/execution_config.h"
#include "core/platform/platform.h"

namespace xllm {
namespace {

class SlowHostRestoreService final : public proto::DistributeWorker {
 public:
  void TransferBlocks(google::protobuf::RpcController* /*unused*/,
                      const proto::BlockTransferInfos* request,
                      proto::TransferStatus* response,
                      google::protobuf::Closure* done) override {
    brpc::ClosureGuard guard(done);
    bthread_usleep(2000000);
    response->set_success_cnt(request->transfer_infos_size());
  }
};

TEST(CommChannelFailureTest, HostRestoreRegistrationRpcHonorsDeadline) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        SlowHostRestoreService service;
        brpc::Server server;
        ASSERT_EQ(server.AddService(&service, brpc::SERVER_DOESNT_OWN_SERVICE),
                  0);
        ASSERT_EQ(server.Start("127.0.0.1:0", nullptr), 0);
        CommChannel channel;
        ASSERT_TRUE(channel.init_brpc(
            butil::endpoint2str(server.listen_address()).c_str()));
        BlockTransferInfo info(/*src_block_id=*/3, /*dst_block_id=*/7);
        info.transfer_type = TransferType::H2D;
        ExecutionConfig::get_instance().forward_execution_timeout_ms(5000);
        channel.transfer_kv_blocks(/*batch_id=*/123, {info});
      },
      "H2D transfer registration RPC failed for batch_id=123.*timeout=1000ms");
}

TEST(CommChannelFailureTest,
     RpcFailureResolvesWithFailureInsteadOfEmptyOutput) {
  auto* closure = new ExecuteModelClosure();
  auto future = closure->promise.getSemiFuture();
  closure->cntl.SetFailed("injected worker disconnect");
  closure->Run();
  EXPECT_FALSE(std::move(future).get().has_value());
  EXPECT_FALSE(HealthCheckManager::instance().is_healthy());
  HealthCheckManager::instance().set_healthy();
}

TEST(CommChannelFailureTest, QwenImageRpcDefaultOnlyAppliesWhileInUse) {
  gflags::FlagSaver restore_flags;
  const auto flag = [] {
    return gflags::GetCommandLineFlagInfoOrDie("max_body_size");
  };
  if (!flag().is_default) {
    GTEST_SKIP() << "Requires the BRPC default";
  }
  const auto original = flag().default_value;
  const auto qwen_default = Platform::is_mlu()
                                ? std::to_string(std::max(std::stoull(original),
                                                          128ULL * 1024 * 1024))
                                : original;
  {
    DiTRpcBodyLimit flux("FluxPipeline");
    EXPECT_EQ(flag().current_value, original);
  }
  {
    DiTRpcBodyLimit first("QwenImage21Pipeline");
    {
      DiTRpcBodyLimit second("QwenImage21Pipeline");
      EXPECT_EQ(flag().current_value, qwen_default);
    }
    EXPECT_EQ(flag().current_value, qwen_default);
  }
  EXPECT_EQ(flag().current_value, original);
  EXPECT_EQ(flag().default_value, original);
  EXPECT_TRUE(flag().is_default);
}

TEST(CommChannelFailureTest, QwenImageRpcDefaultPreservesExplicitLimit) {
  gflags::FlagSaver restore_flags;
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "4096").empty());
  {
    DiTRpcBodyLimit qwen("QwenImage21Pipeline");
    EXPECT_EQ(
        gflags::GetCommandLineFlagInfoOrDie("max_body_size").current_value,
        "4096");
  }
  EXPECT_EQ(gflags::GetCommandLineFlagInfoOrDie("max_body_size").current_value,
            "4096");
}

TEST(CommChannelFailureTest, RpcCapacityIsCapturedAtChannelInitialization) {
  gflags::FlagSaver restore_flags;
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "4096").empty());
  CommChannel channel;
  ASSERT_TRUE(channel.init_brpc("127.0.0.1:1"));
  const uint64_t initial_limit = channel.forward_input_limit();
  EXPECT_GT(initial_limit, 0);
  EXPECT_LT(initial_limit, 4096);
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "8192").empty());
  EXPECT_EQ(channel.forward_input_limit(), initial_limit);
}

TEST(CommChannelFailureTest, RpcCapacityCoversTracedWireRequests) {
  gflags::FlagSaver restore_flags;
  const std::array<uint64_t, 4> body_limits = {256, 16384, 65536, 1048576};
  for (uint64_t body_limit : body_limits) {
    SCOPED_TRACE(body_limit);
    ASSERT_FALSE(gflags::SetCommandLineOption(
                     "max_body_size", std::to_string(body_limit).c_str())
                     .empty());
    CommChannel channel;
    ASSERT_TRUE(channel.init_brpc("127.0.0.1:1"));
    const uint64_t shm_overhead = sizeof(ControlMetadata) + sizeof(uint64_t);
    ASSERT_GT(channel.forward_input_limit(), shm_overhead);

    // Fill the advertised raw payload budget, then let BRPC produce the real
    // envelope with maximum-width trace and correlation IDs.
    proto::ForwardInput input;
    input.mutable_packed_input()->mutable_payload()->resize(
        channel.forward_input_limit() - shm_overhead);
    butil::IOBuf request_body;
    request_body.append(input.SerializeAsString());
    brpc::Controller controller;
    const uint64_t max_id = std::numeric_limits<uint64_t>::max();
    auto* span = brpc::Span::CreateServerSpan("ExecuteModel",
                                              /*trace_id=*/max_id,
                                              /*span_id=*/max_id,
                                              /*parent_span_id=*/max_id,
                                              butil::gettimeofday_us());
    ASSERT_NE(span, nullptr);
    brpc::ControllerPrivateAccessor(&controller).set_span(span);
    butil::IOBuf wire_request;
    const auto* method =
        proto::DistributeWorker::descriptor()->FindMethodByName("ExecuteModel");
    brpc::policy::PackRpcRequest(&wire_request,
                                 /*socket_message=*/nullptr,
                                 /*correlation_id=*/max_id,
                                 method,
                                 &controller,
                                 request_body,
                                 /*auth=*/nullptr);
    ASSERT_FALSE(controller.Failed()) << controller.ErrorText();
    // PRPC's fixed header is outside the body-size limit.
    constexpr uint64_t kPrpcHeaderSize = 12;
    ASSERT_GE(wire_request.size(), kPrpcHeaderSize);
    EXPECT_LE(wire_request.size() - kPrpcHeaderSize, body_limit);
  }
}

TEST(CommChannelFailureTest, RpcCapacityIsZeroWhenEnvelopeCannotFit) {
  gflags::FlagSaver restore_flags;
  ASSERT_FALSE(gflags::SetCommandLineOption("max_body_size", "1").empty());
  CommChannel channel;
  ASSERT_TRUE(channel.init_brpc("127.0.0.1:1"));
  EXPECT_EQ(channel.forward_input_limit(), 0);
}

TEST(CommChannelFailureTest, ShmWriteFailureCancelsGroupWithoutRpcFallback) {
  runtime::Options options;
  options.enable_shm(true).input_shm_size(4096).output_shm_size(4096);
  // Give this channel a unique SHM namespace and attach before it is created.
  // The creator unlinks the name when it releases its exclusive lock. The
  // port must fit in 16 bits because the channel parses host:port.
  const std::string port = std::to_string(20000 + (getpid() % 20000));
  options.master_node_addr("127.0.0.1:" + port);
  const std::string name =
      ForwardSharedMemoryManager::create_unique_name("xllm_" + port,
                                                     /*dp_group=*/0,
                                                     ForwardType::RAW_INPUT,
                                                     /*rank=*/0);
  bool creator = false;
  ForwardSharedMemoryManager peer(name, 4096, creator, ForwardType::RAW_INPUT);
  ShmChannel channel(/*dp_group=*/0, /*rank=*/0, /*is_driver=*/true, options);
  ForwardInput input;
  input.token_ids = torch::zeros({8192}, torch::kInt32);
  folly::Promise<std::optional<RawForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  // No RPC stub is initialized: this must finish locally, not try a fallback.
  channel.execute_model_async(input, promise);
  EXPECT_FALSE(std::move(future).get().has_value());
  EXPECT_TRUE(peer.cancelled());
  EXPECT_FALSE(HealthCheckManager::instance().is_healthy());
  HealthCheckManager::instance().set_healthy();
}

TEST(CommChannelFailureTest, IdleWorkerShutdownLeavesShmGroupActive) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  ASSERT_EXIT(
      {
        const std::string prefix =
            "xllm_idle_worker_" + std::to_string(getpid());
        bool creator = false;
        {
          ForwardSharedMemoryManager peer(
              prefix + "_input", 4096, creator, ForwardType::RAW_INPUT);
          {
            WorkerService service(runtime::Options{},
                                  torch::Device(Platform::type_torch(), 0));
            service.create_polling_shm_thread(
                std::make_unique<ForwardSharedMemoryManager>(
                    prefix + "_input", 4096, creator, ForwardType::RAW_INPUT),
                std::make_unique<ForwardSharedMemoryManager>(
                    prefix + "_output",
                    4096,
                    creator,
                    ForwardType::RAW_OUTPUT));
            alarm(/*seconds=*/10);
          }
          ASSERT_FALSE(peer.cancelled());
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0),
      "");
}

}  // namespace
}  // namespace xllm
