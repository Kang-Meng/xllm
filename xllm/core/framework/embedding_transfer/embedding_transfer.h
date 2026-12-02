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
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/types.h"
#include "core/util/hash_util.h"
#include "embedding_transfer.pb.h"

namespace xllm {

// EPD transfers follow Prepare -> Accept -> Write -> Report -> Finish.
// The Service request UID identifies the receive. Each destination is keyed
// within it by multimodal item index and worker rank.
//
// One deadline governs the exchange:
//   - `lease_expires_at` is when the receiver's lease on its target buffers
//     ends. Prefill owns it: each receive gets one local budget when it is
//     dispatched, and that budget is the only end-to-end deadline. The Service
//     does not supply one. The same instant fences a late Prepare and bounds
//     any write, and a cancel only shortens it.
//
// Prepare reserves one buffer per item on every worker in the selected TP
// group. Workers reject duplicate or expired Prepare calls. A Finish that
// arrives first fences a late Prepare until the lease expires.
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
// readable, cleanup also waits for consumer release, even after a receive
// failure. Workers acknowledge Finish only after
// acquisition closes and all possible writes drain. Buffer reuse also waits
// for tensor aliases and device reads to finish.
//
// `lease_expires_at` bounds receive readiness. Finish retries can
// continue past it because a timed-out receive may still have writes in flight.

// One budget for every request-path RPC, connect included. It must stay well
// under one receive lease so a single slow call cannot spend the whole budget,
// but large enough that Accept still clears a busy encoder control queue.
inline constexpr int32_t kEmbeddingRpcTimeoutMs = 8'000;
// Retry cadence for Finish and Report. Both are bounded by the lease, not by an
// attempt count, so this is only how often they re-check.
inline constexpr auto kEmbeddingRetryInterval = std::chrono::seconds(1);
inline constexpr auto kEmbeddingShutdownTimeout = std::chrono::seconds(30);
// The worker finalizes its transfer within the shutdown bound, then joins its
// staging thread. The margin keeps the RPC from expiring before the worker
// finishes its own teardown.
inline constexpr int32_t kEmbeddingShutdownRpcTimeoutMs = static_cast<int32_t>(
    std::chrono::duration_cast<std::chrono::milliseconds>(
        kEmbeddingShutdownTimeout + std::chrono::seconds(5))
        .count());

// Current wall-clock time as Unix milliseconds. Sender and receiver deadline
// checks share this clock source.
inline int64_t unix_ms_now() { return absl::ToUnixMillis(absl::Now()); }

// Remaining wall-clock wait until an untrusted unix-ms deadline, clamped to a
// representable steady-clock duration. Empty when the deadline already passed
// or is too far in the future to convert safely.
inline std::optional<std::chrono::milliseconds> remaining_wait_unix_ms(
    int64_t deadline_unix_ms) {
  const auto now = std::chrono::steady_clock::now();
  const int64_t wall_ms = unix_ms_now();
  if (deadline_unix_ms <= wall_ms) {
    return std::nullopt;
  }
  const int64_t max_wait_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::time_point::max() - now)
          .count();
  if (deadline_unix_ms - wall_ms > max_wait_ms) {
    return std::nullopt;
  }
  return std::chrono::milliseconds(deadline_unix_ms - wall_ms);
}

// What the Prefill master tells its workers to receive. Columns and dtype are
// properties of the receiving model, so the worker derives them locally.
struct EmbeddingReceiveItem {
  uint32_t mm_item_index = 0;
  // Content identity used to attach the received tensor to the scheduled
  // multimodal item.
  XXH3Key mm_hash;
  int64_t rows = 0;
};

// Where one remote encoder output comes from. The fields mirror
// EmbeddingReceiveItem because the coordinator forwards them to its workers;
// they are flattened here so reading the source manifest does not require a
// second hop.
struct EmbeddingReceiveSource {
  std::string endpoint;
  uint32_t mm_item_index = 0;
  XXH3Key mm_hash;
  int64_t rows = 0;
};

// Byte count of one contiguous tensor, or nullopt when the shape or dtype is
// unusable.
std::optional<int64_t> embedding_nbytes(torch::IntArrayRef shape,
                                        torch::ScalarType dtype);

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
  // Content identity of the multimodal item. The Service request UID remains
  // the receive session key; mm_hash identifies the embedding itself.
  XXH3Key mm_hash;
};

inline bool operator==(const EmbeddingDeliveryIdentity& left,
                       const EmbeddingDeliveryIdentity& right) {
  return left.request_uid == right.request_uid &&
         left.mm_item_index == right.mm_item_index &&
         left.mm_hash == right.mm_hash;
}

class EmbeddingDeliveryIdentityHash final {
 public:
  size_t operator()(const EmbeddingDeliveryIdentity& identity) const {
    return absl::HashOf(
        identity.request_uid,
        identity.mm_item_index,
        std::string_view(reinterpret_cast<const char*>(identity.mm_hash.data),
                         sizeof(identity.mm_hash.data)));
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
  // Targets are in ascending rank order. Each length must equal one source
  // output, which the sender checks against the staged tensor.
  std::vector<EmbeddingWriteTarget> targets;
  // The part of the receiver's lease still left when the plan is submitted. It
  // travels as a relative budget because an absolute instant would need both
  // hosts to agree on wall-clock time.
  std::chrono::milliseconds remaining_budget{0};
};

// Values match proto::EmbeddingAcceptCode; checked by the codec.
enum class EmbeddingAcceptCode : int32_t {
  // The encoder accepted the plan. Write completion is reported separately.
  ACCEPTED = 1,
  // The source never wrote the targets.
  REJECTED = 2,
  // The outcome is unknown; the source may have written the targets.
  UNKNOWN = 3
};

struct EmbeddingDeliveryAcceptance {
  EmbeddingAcceptCode code = EmbeddingAcceptCode::REJECTED;
  std::string detail;
};

struct EmbeddingReceivePreparation {
  Status status;
  // Targets follow the request manifest order.
  std::vector<EmbeddingWriteTarget> targets;
  // False when Prepare rejects this attempt without reserving memory. A false
  // rank is known to hold nothing, so it is not part of the Finish fence that
  // confirms all writes have drained.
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

void embedding_receive_item_to_proto(const EmbeddingReceiveItem& item,
                                     proto::EmbeddingReceiveItem* proto_item);
std::optional<std::vector<EmbeddingReceiveItem>>
proto_to_embedding_receive_items(
    const proto::PrepareEmbeddingReceiveRequest& request);

void embedding_receive_preparation_to_proto(
    const EmbeddingReceivePreparation& preparation,
    proto::PrepareEmbeddingReceiveResponse* response);
// A failed RPC clears the response; an unset or unknown code means
// UNAVAILABLE, and an absent allocation flag means memory may be held.
EmbeddingReceivePreparation proto_to_embedding_receive_preparation(
    const proto::PrepareEmbeddingReceiveResponse& response);
// Checks a prepared target against the worker rank. The worker sizes the
// allocation from its own model, so only the range structure, alignment and
// rank are checked here.
bool is_valid_embedding_receive_target(const EmbeddingWriteTarget& target,
                                       uint32_t rank);

}  // namespace xllm
