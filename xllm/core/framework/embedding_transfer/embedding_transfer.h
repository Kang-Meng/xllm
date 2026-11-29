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

#include <absl/hash/hash.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/common/types.h"
#include "core/framework/encoder_result.h"
#include "embedding_transfer.pb.h"

namespace xllm {

// EPD transfers follow Prepare -> Accept -> Write -> Report -> Finish.
// The Service request UID identifies the receive. Each destination is keyed
// within it by multimodal item index and worker rank.
//
// Prepare reserves one buffer per item on every worker in the selected TP
// group. Workers reject duplicate or expired Prepare calls. A Finish that
// arrives first fences a late Prepare until the fixed Unix Prepare deadline.
//
// Prefill submits one Accept per item. Its layout and remaining budget let
// the encoder reserve the delivery before the output is ready. A lost reply
// leaves writes possible. Rejection, including a second Accept for the same
// identity, lets Finish mark that item as unwritten.
//
// After staging, the encoder writes each target at most once and retries
// unacknowledged Reports with capped attempts and exponential backoff. Each
// worker keeps the first terminal write result. Prefill makes an item readable
// only after every target rank acknowledges a successful write.
//
// Finish waits for outstanding Prepare and Accept calls. Once any item is
// readable, cleanup also waits for consumer release and the last dispatch
// pin, even after a receive failure. Workers acknowledge Finish only after
// acquisition closes and all possible writes drain. Buffer reuse also waits
// for tensor aliases and device reads to finish.
//
// The steady-clock timeout bounds receive readiness. Finish retries can
// continue past it because a timed-out receive may still have writes in flight.

inline constexpr auto kEmbeddingOperationTimeout = std::chrono::seconds(15);
inline constexpr auto kEmbeddingShutdownTimeout = std::chrono::seconds(30);

// PENDING means a write may still start or run. Every terminal state
// guarantees no write remains. FAILED means a submitted write has ended
// unsuccessfully or a target failed before submission. NOT_WRITTEN means no
// write was performed.
enum class EmbeddingTargetWriteState {
  PENDING,
  SUCCEEDED,
  FAILED,
  NOT_WRITTEN
};

struct EmbeddingDeliveryIdentity {
  std::string request_uid;
  uint32_t mm_item_index = 0;
};

inline bool operator==(const EmbeddingDeliveryIdentity& left,
                       const EmbeddingDeliveryIdentity& right) {
  return left.request_uid == right.request_uid &&
         left.mm_item_index == right.mm_item_index;
}

class EmbeddingDeliveryIdentityHash final {
 public:
  size_t operator()(const EmbeddingDeliveryIdentity& identity) const {
    return absl::HashOf(identity.request_uid, identity.mm_item_index);
  }
};

struct EmbeddingWriteTarget {
  uint32_t rank = 0;
  uint64_t address = 0;
  uint64_t length = 0;
  std::string endpoint;
};

struct EmbeddingDeliveryPlan {
  EmbeddingDeliveryIdentity identity;
  std::string report_endpoint;
  // Targets are in ascending rank order.
  std::vector<EmbeddingWriteTarget> targets;
  EmbeddingTensorSpec tensor;
  std::chrono::milliseconds remaining_budget{0};
};

// Values match proto::EmbeddingAcceptCode; checked by the codec.
enum class EmbeddingAcceptCode : int32_t {
  // The encoder accepted the plan. Write completion is reported separately.
  ACCEPTED = 1,
  // The source never wrote the targets.
  REJECTED = 2,
  // The outcome is unknown; the source may have written the targets.
  UNKNOWN = 4
};

struct EmbeddingDeliveryAcceptance {
  EmbeddingAcceptCode code = EmbeddingAcceptCode::REJECTED;
  std::string detail;
};

struct EmbeddingReceivePreparation {
  Status status;
  // Targets follow the request manifest order.
  std::vector<EmbeddingWriteTarget> targets;
  // False when Prepare rejects this attempt without reserving memory.
  bool may_hold_allocation = true;
};

struct EmbeddingTargetReport {
  EmbeddingDeliveryIdentity identity;
  // Global worker rank that owns the target.
  uint32_t rank = 0;
  EmbeddingTargetWriteState write_state = EmbeddingTargetWriteState::PENDING;
};

struct EmbeddingTargetAck {
  EmbeddingDeliveryIdentity identity;
  uint32_t rank = 0;
  // Unset acknowledges a report without an associated receive item.
  std::optional<EmbeddingTargetWriteState> write_state;
};

// One source-to-target write. The caller keeps the source alive until this
// write completes.
struct EmbeddingWrite {
  const torch::Tensor* source = nullptr;
  EmbeddingWriteTarget target;
};

// Writes may come from different sources and share transport submissions.
// Complete each write once with its input index and terminal state, on the
// calling thread. Release DMA and transport resources before the final
// callback, which may release the last source.
class EmbeddingTransfer {
 public:
  using WriteCompletion =
      std::function<void(size_t, EmbeddingTargetWriteState)>;

  virtual ~EmbeddingTransfer() = default;
  virtual void write_batch(std::span<const EmbeddingWrite> writes,
                           const WriteCompletion& complete) = 0;
};

void embedding_delivery_plan_to_proto(const EmbeddingDeliveryPlan& plan,
                                      proto::EmbeddingDeliveryPlan* proto_plan);
std::optional<EmbeddingDeliveryPlan> proto_to_embedding_delivery_plan(
    const proto::EmbeddingDeliveryPlan& proto_plan);

void embedding_delivery_acceptance_to_proto(
    const EmbeddingDeliveryAcceptance& acceptance,
    proto::AcceptEmbeddingDeliveryResponse* response);
// An unset or unknown wire code decodes as UNKNOWN.
EmbeddingDeliveryAcceptance proto_to_embedding_delivery_acceptance(
    proto::AcceptEmbeddingDeliveryResponse response);

void embedding_target_reports_to_proto(
    const std::vector<EmbeddingTargetReport>& reports,
    proto::ReportEmbeddingDeliveryRequest* request);
// Drops reports without a terminal write state; they stay unacknowledged.
std::vector<EmbeddingTargetReport> proto_to_embedding_target_reports(
    const proto::ReportEmbeddingDeliveryRequest& request);

void embedding_target_acks_to_proto(
    const std::vector<EmbeddingTargetAck>& acks,
    proto::ReportEmbeddingDeliveryResponse* response);
std::vector<EmbeddingTargetAck> proto_to_embedding_target_acks(
    const proto::ReportEmbeddingDeliveryResponse& response);

void embedding_receive_item_to_proto(const EmbeddingTensorSpec& spec,
                                     uint32_t mm_item_index,
                                     proto::EmbeddingReceiveTensor* tensor);
std::optional<std::vector<EmbeddingItemDescriptor>>
proto_to_embedding_receive_items(
    const proto::PrepareEmbeddingReceiveRequest& request);

void embedding_receive_preparation_to_proto(
    const EmbeddingReceivePreparation& preparation,
    proto::PrepareEmbeddingReceiveResponse* response);
// A failed RPC clears the response; an unset or unknown code means
// UNAVAILABLE, and an absent allocation flag means memory may be held.
EmbeddingReceivePreparation proto_to_embedding_receive_preparation(
    const proto::PrepareEmbeddingReceiveResponse& response);
// Checks a prepared target against the requested layout and worker rank.
bool is_valid_embedding_receive_target(const EmbeddingWriteTarget& target,
                                       const EmbeddingTensorSpec& spec,
                                       uint32_t rank);

}  // namespace xllm
