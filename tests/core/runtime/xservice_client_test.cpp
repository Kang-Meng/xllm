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

#include "core/runtime/xservice_client.h"

#include <brpc/controller.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <etcd/SyncClient.hpp>
#include <etcd/v3/action_constants.hpp>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <shared_mutex>
#include <string>
#include <thread>

#include "core/common/etcd_schema.h"
#include "core/framework/request/request_output.h"
#include "core/framework/request/usage.h"
#include "tests/core/common/etcd_registry_fixture.h"

namespace xllm {
namespace {

using test::FakeRegistry;

InstanceInfo instance() {
  InstanceInfo info;
  info.name = "127.0.0.1:9";
  info.type = "PREFILL";
  return info;
}

TEST(DisaggStreamGenerationProtoTest, RoundTripsRequestMetrics) {
  proto::DisaggStreamGeneration source;
  source.set_publish_usage(true);
  proto::PerRequestMetrics* metrics = source.mutable_metrics();
  metrics->set_queue_time_ms(12.5);
  metrics->set_time_to_first_token_ms(75.25);
  metrics->set_time_to_first_content_token_ms(90.75);
  metrics->set_generation_time_ms(200.5);

  proto::DisaggStreamGeneration decoded;
  ASSERT_TRUE(decoded.ParseFromString(source.SerializeAsString()));
  ASSERT_TRUE(decoded.has_metrics());
  EXPECT_TRUE(decoded.has_publish_usage());
  EXPECT_TRUE(decoded.publish_usage());
  EXPECT_DOUBLE_EQ(decoded.metrics().queue_time_ms(), 12.5);
  EXPECT_DOUBLE_EQ(decoded.metrics().time_to_first_token_ms(), 75.25);
  EXPECT_DOUBLE_EQ(decoded.metrics().time_to_first_content_token_ms(), 90.75);
  EXPECT_DOUBLE_EQ(decoded.metrics().generation_time_ms(), 200.5);
}

std::string registered_incarnation(const FakeRegistry& registry) {
  const std::string key =
      std::string(etcd_schema::kPrefillInstancePrefix) + instance().name;
  etcd::SyncClient reader(registry.address());
  const auto response = reader.get(key);
  if (response.error_code() == etcdv3::ERROR_KEY_NOT_FOUND) {
    return {};
  }
  CHECK(response.is_ok()) << response.error_message();
  CHECK_GT(response.value().lease(), 0);
  const auto lease = reader.leasetimetolive(response.value().lease());
  CHECK(lease.is_ok()) << lease.error_message();
  CHECK_GT(lease.value().ttl(), 0);
  return nlohmann::json::parse(response.value().as_string())
      .at("incarnation_id")
      .get<std::string>();
}

}  // namespace

class XServiceClientTestPeer final {
 public:
  static std::unique_ptr<XServiceClient> make_client() {
    return std::unique_ptr<XServiceClient>(new XServiceClient());
  }

  static bool publish_master(XServiceClient& client, const std::string& addr) {
    if (!client.connect_to_xservice(addr)) {
      return false;
    }
    std::string old_addr;
    {
      std::unique_lock<std::shared_mutex> lock(client.mutex_);
      old_addr = client.master_xservice_addr_;
      client.master_xservice_addr_ = addr;
    }
    if (!old_addr.empty() && old_addr != addr) {
      client.disconnect_xservice(old_addr);
    }
    return true;
  }

  static bool with_master(
      XServiceClient& client,
      const std::function<void(xllm_service::proto::XllmRpcService_Stub*)>& fn,
      std::string* addr) {
    return client.with_master_stub(fn, addr);
  }
};

namespace {

TEST(XServiceClientControlPlaneTest, HandoverDoesNotWaitForOldMasterRpc) {
  using namespace std::chrono_literals;
  auto client = XServiceClientTestPeer::make_client();
  const std::string old_addr = "127.0.0.1:9";
  const std::string new_addr = "127.0.0.1:10";
  ASSERT_TRUE(XServiceClientTestPeer::publish_master(*client, old_addr));

  std::promise<void> in_old_call;
  std::promise<void> release_old_call;
  auto old_started = in_old_call.get_future();
  auto may_finish = release_old_call.get_future();
  auto old_call = std::async(std::launch::async, [&] {
    std::string attempted;
    const bool issued = XServiceClientTestPeer::with_master(
        *client,
        [&](auto* stub) {
          in_old_call.set_value();
          may_finish.wait();
          // The peer can still make a call after the routing table has erased
          // it. The reply is irrelevant; use loopback and a bounded deadline.
          brpc::Controller controller;
          controller.set_timeout_ms(30);
          xllm_service::proto::HeartbeatRequest req;
          xllm_service::proto::Status response;
          stub->Heartbeat(&controller, &req, &response, nullptr);
        },
        &attempted);
    return issued && attempted == old_addr;
  });
  const bool entered = old_started.wait_for(2s) == std::future_status::ready;
  auto handover = std::async(std::launch::async, [&] {
    return XServiceClientTestPeer::publish_master(*client, new_addr);
  });
  const bool switched_while_old_call_pending =
      handover.wait_for(1s) == std::future_status::ready;
  std::string attempted;
  const bool new_call_issued =
      switched_while_old_call_pending &&
      XServiceClientTestPeer::with_master(*client, [](auto*) {}, &attempted);

  release_old_call.set_value();
  EXPECT_TRUE(old_call.get());
  EXPECT_TRUE(handover.get());
  EXPECT_TRUE(entered);
  EXPECT_TRUE(switched_while_old_call_pending);
  EXPECT_TRUE(new_call_issued);
  EXPECT_EQ(attempted, new_addr);
}

TEST(XServiceClientLifecycleDeathTest, ReinitializesAfterCompleteShutdown) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        // Exercise proxy isolation even when the runner has no proxy settings.
        setenv("grpc_proxy", "http://127.0.0.1:0", /*overwrite=*/1);
        unsetenv("no_grpc_proxy");
        unsetenv("no_proxy");
        FakeRegistry registry;
        auto* client = XServiceClient::get_instance();
        if (!client->init(registry.address(), "first")) {
          _exit(1);
        }
        client->register_instance(instance());
        const std::string first = registered_incarnation(registry);
        client->withdraw_instance_registration();
        if (!registered_incarnation(registry).empty()) {
          _exit(6);
        }
        client->shutdown();
        if (client->initialize_done()) {
          _exit(2);
        }
        if (!client->init(registry.address(), "second")) {
          _exit(3);
        }
        client->register_instance(instance());
        if (first.empty() || first == registered_incarnation(registry)) {
          _exit(4);
        }
        client->shutdown();
        client->shutdown();
        _exit(client->initialize_done() ? 5 : 0);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

TEST(XServiceClientLifecycleDeathTest, CancelsRegistrationThroughPublicEntry) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        FakeRegistry registry(
            /*mode=*/FakeRegistry::Mode::REGISTRATION_FAILURE);
        auto* client = XServiceClient::get_instance();
        if (!client->init(registry.address(), "cancel")) {
          _exit(1);
        }
        auto started = registry.first_attempt();
        std::thread registration(
            [&] { client->register_instance(instance()); });
        if (started.wait_for(std::chrono::seconds(1)) !=
            std::future_status::ready) {
          _exit(2);
        }
        // Snapshot readers must complete while registration is retrying.
        auto read = std::async(std::launch::async, [&] {
          return !client->registered_provider_snapshot().has_value();
        });
        if (read.wait_for(std::chrono::seconds(1)) !=
            std::future_status::ready) {
          _exit(5);
        }
        if (!read.get()) {
          _exit(6);
        }

        const auto start = std::chrono::steady_clock::now();
        client->shutdown();
        registration.join();
        if (std::chrono::steady_clock::now() - start >
            std::chrono::milliseconds(500)) {
          _exit(3);
        }
        const int32_t count = registry.attempts();
        client->register_instance(instance());
        _exit(!client->initialize_done() && registry.attempts() == count ? 0
                                                                         : 4);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

TEST(XServiceClientLifecycleDeathTest, CancelsInitializationWaitingForMaster) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        alarm(5);
        FakeRegistry registry(/*mode=*/FakeRegistry::Mode::MASTER_UNAVAILABLE);
        auto* client = XServiceClient::get_instance();
        auto started = registry.first_attempt();
        bool initialized = true;
        std::thread initialization(
            [&] { initialized = client->init(registry.address(), "waiting"); });
        if (started.wait_for(std::chrono::seconds(1)) !=
            std::future_status::ready) {
          _exit(1);
        }
        client->shutdown();
        initialization.join();
        _exit(!initialized && !client->initialize_done() ? 0 : 2);
      },
      ::testing::ExitedWithCode(0),
      ".*");
}

}  // namespace
}  // namespace xllm
