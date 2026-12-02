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

#include "core/framework/embedding_transfer/embedding_transfer.h"

#include <glog/logging.h>

#include <limits>
#include <utility>

#include "core/util/registered_slab_pool.h"

namespace xllm {

std::optional<int64_t> embedding_nbytes(torch::IntArrayRef shape,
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
namespace {

static_assert(static_cast<int32_t>(EmbeddingAcceptCode::ACCEPTED) ==
              proto::EMBEDDING_ACCEPT_CODE_ACCEPTED);
static_assert(static_cast<int32_t>(EmbeddingAcceptCode::REJECTED) ==
              proto::EMBEDDING_ACCEPT_CODE_REJECTED);
static_assert(static_cast<int32_t>(EmbeddingAcceptCode::UNKNOWN) ==
              proto::EMBEDDING_ACCEPT_CODE_UNKNOWN);

proto::EmbeddingReceiveCode embedding_receive_code_to_proto(StatusCode code) {
  switch (code) {
    case StatusCode::OK:
      return proto::EMBEDDING_RECEIVE_CODE_OK;
    case StatusCode::INVALID_ARGUMENT:
      return proto::EMBEDDING_RECEIVE_CODE_INVALID;
    case StatusCode::RESOURCE_EXHAUSTED:
      return proto::EMBEDDING_RECEIVE_CODE_RESOURCE_EXHAUSTED;
    case StatusCode::DEADLINE_EXCEEDED:
      return proto::EMBEDDING_RECEIVE_CODE_DEADLINE_EXCEEDED;
    case StatusCode::UNAVAILABLE:
      return proto::EMBEDDING_RECEIVE_CODE_UNAVAILABLE;
    default:
      LOG(FATAL) << "Unsupported embedding receive status code: "
                 << static_cast<int32_t>(code);
  }
}

Status proto_to_embedding_receive_error(proto::EmbeddingReceiveCode code,
                                        const std::string& detail) {
  switch (code) {
    case proto::EMBEDDING_RECEIVE_CODE_INVALID:
      return {StatusCode::INVALID_ARGUMENT, detail};
    case proto::EMBEDDING_RECEIVE_CODE_RESOURCE_EXHAUSTED:
      return {StatusCode::RESOURCE_EXHAUSTED, detail};
    case proto::EMBEDDING_RECEIVE_CODE_DEADLINE_EXCEEDED:
      return {StatusCode::DEADLINE_EXCEEDED, detail};
    case proto::EMBEDDING_RECEIVE_CODE_UNAVAILABLE:
      return {StatusCode::UNAVAILABLE, detail};
    default:
      return {StatusCode::UNAVAILABLE,
              "worker receive response is unavailable"};
  }
}

std::optional<EmbeddingTargetWriteState> proto_to_target_write_state(
    proto::EmbeddingTargetWriteState state) {
  switch (state) {
    case proto::EMBEDDING_TARGET_WRITE_STATE_SUCCEEDED:
      return EmbeddingTargetWriteState::SUCCEEDED;
    case proto::EMBEDDING_TARGET_WRITE_STATE_FAILED:
      return EmbeddingTargetWriteState::FAILED;
    case proto::EMBEDDING_TARGET_WRITE_STATE_NOT_WRITTEN:
      return EmbeddingTargetWriteState::NOT_WRITTEN;
    default:
      return std::nullopt;
  }
}

void embedding_write_target_to_proto(
    const EmbeddingWriteTarget& target,
    proto::EmbeddingWriteTarget* proto_target) {
  proto_target->set_rank(target.rank);
  proto_target->set_address(target.address);
  proto_target->set_length(target.length);
  proto_target->set_endpoint(target.endpoint);
}

EmbeddingWriteTarget proto_to_embedding_write_target(
    const proto::EmbeddingWriteTarget& proto_target) {
  return EmbeddingWriteTarget{.rank = proto_target.rank(),
                              .address = proto_target.address(),
                              .length = proto_target.length(),
                              .endpoint = proto_target.endpoint()};
}

proto::EmbeddingAcceptCode embedding_accept_code_to_proto(
    EmbeddingAcceptCode code) {
  return static_cast<proto::EmbeddingAcceptCode>(code);
}

// An unset or unknown wire code has no domain value.
std::optional<EmbeddingAcceptCode> proto_to_embedding_accept_code(
    proto::EmbeddingAcceptCode code) {
  if (code == proto::EMBEDDING_ACCEPT_CODE_UNSPECIFIED ||
      !proto::EmbeddingAcceptCode_IsValid(code)) {
    return std::nullopt;
  }
  return static_cast<EmbeddingAcceptCode>(code);
}

proto::EmbeddingTargetWriteState target_write_state_to_proto(
    EmbeddingTargetWriteState state) {
  switch (state) {
    case EmbeddingTargetWriteState::SUCCEEDED:
      return proto::EMBEDDING_TARGET_WRITE_STATE_SUCCEEDED;
    case EmbeddingTargetWriteState::FAILED:
      return proto::EMBEDDING_TARGET_WRITE_STATE_FAILED;
    case EmbeddingTargetWriteState::NOT_WRITTEN:
      return proto::EMBEDDING_TARGET_WRITE_STATE_NOT_WRITTEN;
    case EmbeddingTargetWriteState::PENDING:
      break;
  }
  LOG(FATAL) << "Embedding report requires a terminal write state";
}

// A wire hash is either the full key or an encoding error. It must not fold
// into the all-zero key, which is itself a legal identity.
std::optional<XXH3Key> proto_to_mm_hash(const std::string& bytes) {
  if (bytes.size() != sizeof(XXH3Key::data)) {
    return std::nullopt;
  }
  return XXH3Key(reinterpret_cast<const uint8_t*>(bytes.data()));
}

void mm_hash_to_proto(const XXH3Key& key, std::string* bytes) {
  bytes->assign(reinterpret_cast<const char*>(key.data), sizeof(key.data));
}

void embedding_delivery_identity_to_proto(
    const EmbeddingDeliveryIdentity& identity,
    proto::EmbeddingDeliveryIdentity* proto_identity) {
  proto_identity->set_request_uid(identity.request_uid);
  proto_identity->set_mm_item_index(identity.mm_item_index);
  mm_hash_to_proto(identity.mm_hash, proto_identity->mutable_mm_hash());
}

// A target must be a nonnull range of exactly the embedding byte count.
bool is_valid_target_range(const EmbeddingWriteTarget& target,
                           uint64_t nbytes) {
  return target.address != 0 && target.length == nbytes &&
         target.address <= std::numeric_limits<uint64_t>::max() - target.length;
}

// A plan is decoded before the source exists, so only its range structure can
// be checked here; the sender checks each length against the staged tensor.
bool is_valid_unbounded_target(const EmbeddingWriteTarget& target) {
  return target.address != 0 && target.length != 0 &&
         target.address <= std::numeric_limits<uint64_t>::max() - target.length;
}

}  // namespace

void embedding_delivery_plan_to_proto(
    const EmbeddingDeliveryPlan& plan,
    proto::EmbeddingDeliveryPlan* proto_plan) {
  embedding_delivery_identity_to_proto(plan.identity,
                                       proto_plan->mutable_identity());
  proto_plan->set_report_endpoint(plan.report_endpoint);
  proto_plan->mutable_targets()->Reserve(
      static_cast<int32_t>(plan.targets.size()));
  for (const auto& target : plan.targets) {
    embedding_write_target_to_proto(target, proto_plan->add_targets());
  }
  proto_plan->set_remaining_budget_ms(static_cast<uint32_t>(std::min<int64_t>(
      plan.remaining_budget.count(), std::numeric_limits<uint32_t>::max())));
}

std::optional<EmbeddingDeliveryPlan> proto_to_embedding_delivery_plan(
    const proto::EmbeddingDeliveryPlan& proto_plan) {
  const auto& identity = proto_plan.identity();
  const auto mm_hash = proto_to_mm_hash(identity.mm_hash());
  if (identity.request_uid().empty() || proto_plan.report_endpoint().empty() ||
      proto_plan.targets_size() == 0 || proto_plan.remaining_budget_ms() == 0 ||
      !mm_hash) {
    return std::nullopt;
  }
  EmbeddingDeliveryPlan plan;
  plan.identity = {identity.request_uid(), identity.mm_item_index(), *mm_hash};
  plan.report_endpoint = proto_plan.report_endpoint();
  plan.remaining_budget =
      std::chrono::milliseconds(proto_plan.remaining_budget_ms());
  plan.targets.reserve(proto_plan.targets_size());
  for (const auto& proto_target : proto_plan.targets()) {
    auto target = proto_to_embedding_write_target(proto_target);
    if (!is_valid_unbounded_target(target) ||
        (!plan.targets.empty() && target.rank <= plan.targets.back().rank)) {
      return std::nullopt;
    }
    plan.targets.emplace_back(std::move(target));
  }
  return plan;
}

void embedding_delivery_acceptance_to_proto(
    const EmbeddingDeliveryAcceptance& acceptance,
    proto::AcceptEmbeddingDeliveryResponse* response) {
  response->set_code(embedding_accept_code_to_proto(acceptance.code));
  response->set_detail(acceptance.detail);
}

EmbeddingDeliveryAcceptance proto_to_embedding_delivery_acceptance(
    proto::AcceptEmbeddingDeliveryResponse response) {
  const auto code = proto_to_embedding_accept_code(response.code());
  if (!code) {
    return {EmbeddingAcceptCode::UNKNOWN, "embedding acceptance is unknown"};
  }
  if (*code == EmbeddingAcceptCode::ACCEPTED) {
    return {*code, {}};
  }
  return {*code, std::move(*response.mutable_detail())};
}

void embedding_target_reports_to_proto(
    const std::vector<EmbeddingTargetReport>& reports,
    proto::ReportEmbeddingDeliveryRequest* request) {
  request->mutable_reports()->Reserve(static_cast<int32_t>(reports.size()));
  for (const auto& report : reports) {
    auto* proto_report = request->add_reports();
    embedding_delivery_identity_to_proto(report.identity,
                                         proto_report->mutable_identity());
    proto_report->set_rank(report.rank);
    proto_report->set_write_state(
        target_write_state_to_proto(report.write_state));
  }
}

std::vector<EmbeddingTargetReport> proto_to_embedding_target_reports(
    const proto::ReportEmbeddingDeliveryRequest& request) {
  std::vector<EmbeddingTargetReport> reports;
  reports.reserve(request.reports_size());
  for (const auto& proto_report : request.reports()) {
    const auto write_state =
        proto_to_target_write_state(proto_report.write_state());
    if (!write_state) {
      continue;
    }
    const auto& identity = proto_report.identity();
    const auto mm_hash = proto_to_mm_hash(identity.mm_hash());
    if (!mm_hash) {
      LOG(ERROR) << "Dropping embedding report with an invalid mm_hash";
      continue;
    }
    reports.emplace_back(
        EmbeddingTargetReport{.identity = {identity.request_uid(),
                                           identity.mm_item_index(),
                                           *mm_hash},
                              .rank = proto_report.rank(),
                              .write_state = *write_state});
  }
  return reports;
}

void embedding_target_acks_to_proto(
    const std::vector<EmbeddingTargetAck>& acks,
    proto::ReportEmbeddingDeliveryResponse* response) {
  response->mutable_acknowledged_targets()->Reserve(
      static_cast<int32_t>(acks.size()));
  for (const auto& ack : acks) {
    auto* proto_ack = response->add_acknowledged_targets();
    proto_ack->set_rank(ack.rank);
    embedding_delivery_identity_to_proto(ack.identity,
                                         proto_ack->mutable_identity());
    if (ack.write_state) {
      proto_ack->set_write_state(target_write_state_to_proto(*ack.write_state));
    }
  }
}

std::vector<EmbeddingTargetAck> proto_to_embedding_target_acks(
    const proto::ReportEmbeddingDeliveryResponse& response) {
  std::vector<EmbeddingTargetAck> acks;
  acks.reserve(response.acknowledged_targets_size());
  for (const auto& proto_ack : response.acknowledged_targets()) {
    const auto& identity = proto_ack.identity();
    const auto mm_hash = proto_to_mm_hash(identity.mm_hash());
    if (!mm_hash) {
      LOG(ERROR) << "Dropping embedding ack with an invalid mm_hash";
      continue;
    }
    acks.emplace_back(EmbeddingTargetAck{
        .identity = {identity.request_uid(),
                     identity.mm_item_index(),
                     *mm_hash},
        .rank = proto_ack.rank(),
        .write_state = proto_to_target_write_state(proto_ack.write_state())});
  }
  return acks;
}

void embedding_receive_item_to_proto(const EmbeddingReceiveItem& item,
                                     proto::EmbeddingReceiveItem* proto_item) {
  proto_item->set_mm_item_index(item.mm_item_index);
  mm_hash_to_proto(item.mm_hash, proto_item->mutable_mm_hash());
  proto_item->set_rows(static_cast<uint64_t>(item.rows));
}

std::optional<std::vector<EmbeddingReceiveItem>>
proto_to_embedding_receive_items(
    const proto::PrepareEmbeddingReceiveRequest& request) {
  std::vector<EmbeddingReceiveItem> items;
  items.reserve(request.items_size());
  for (const auto& proto_item : request.items()) {
    const auto mm_hash = proto_to_mm_hash(proto_item.mm_hash());
    if (!proto_item.has_mm_item_index() || proto_item.rows() == 0 ||
        proto_item.rows() >
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        !mm_hash) {
      return std::nullopt;
    }
    items.emplace_back(
        EmbeddingReceiveItem{.mm_item_index = proto_item.mm_item_index(),
                             .mm_hash = *mm_hash,
                             .rows = static_cast<int64_t>(proto_item.rows())});
  }
  return items;
}

void embedding_receive_preparation_to_proto(
    const EmbeddingReceivePreparation& preparation,
    proto::PrepareEmbeddingReceiveResponse* response) {
  response->set_code(
      embedding_receive_code_to_proto(preparation.status.code()));
  response->set_detail(preparation.status.message());
  response->set_may_hold_allocation(preparation.may_hold_allocation);
  response->mutable_targets()->Reserve(
      static_cast<int32_t>(preparation.targets.size()));
  for (const auto& target : preparation.targets) {
    embedding_write_target_to_proto(target, response->add_targets());
  }
}

EmbeddingReceivePreparation proto_to_embedding_receive_preparation(
    const proto::PrepareEmbeddingReceiveResponse& response) {
  EmbeddingReceivePreparation preparation;
  if (response.code() != proto::EMBEDDING_RECEIVE_CODE_OK) {
    preparation.status =
        proto_to_embedding_receive_error(response.code(), response.detail());
  }
  preparation.may_hold_allocation =
      !response.has_may_hold_allocation() || response.may_hold_allocation();
  preparation.targets.reserve(response.targets_size());
  for (const auto& target : response.targets()) {
    preparation.targets.emplace_back(proto_to_embedding_write_target(target));
  }
  return preparation;
}

bool is_valid_embedding_receive_target(const EmbeddingWriteTarget& target,
                                       uint32_t rank) {
  return target.rank == rank && is_valid_unbounded_target(target) &&
         target.address % RegisteredSlabPool::kAlignment == 0;
}

}  // namespace xllm
