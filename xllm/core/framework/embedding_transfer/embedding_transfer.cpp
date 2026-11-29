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

void embedding_delivery_identity_to_proto(
    const EmbeddingDeliveryIdentity& identity,
    proto::EmbeddingDeliveryIdentity* proto_identity) {
  proto_identity->set_request_uid(identity.request_uid);
  proto_identity->set_mm_item_index(identity.mm_item_index);
}

// A target must be a nonnull range of exactly the embedding byte count.
bool is_valid_target_range(const EmbeddingWriteTarget& target,
                           uint64_t nbytes) {
  return target.address != 0 && target.length == nbytes &&
         target.address <= std::numeric_limits<uint64_t>::max() - target.length;
}

void embedding_tensor_layout_to_proto(const EmbeddingTensorSpec& spec,
                                      proto::EmbeddingTensorLayout* layout) {
  embedding_tensor_spec_to_proto(
      spec, layout->mutable_shape(), layout->mutable_datatype());
}

void proto_to_embedding_tensor_layout(
    const proto::EmbeddingTensorLayout& layout,
    EmbeddingTensorSpec* spec) {
  proto_to_embedding_tensor_spec(layout.shape(), layout.datatype(), spec);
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
  embedding_tensor_layout_to_proto(plan.tensor, proto_plan->mutable_tensor());
  proto_plan->set_remaining_budget_ms(
      static_cast<uint32_t>(plan.remaining_budget.count()));
}

std::optional<EmbeddingDeliveryPlan> proto_to_embedding_delivery_plan(
    const proto::EmbeddingDeliveryPlan& proto_plan) {
  const auto& identity = proto_plan.identity();
  if (identity.request_uid().empty() || proto_plan.report_endpoint().empty() ||
      proto_plan.targets_size() == 0 || !proto_plan.has_tensor() ||
      proto_plan.remaining_budget_ms() == 0) {
    return std::nullopt;
  }
  EmbeddingDeliveryPlan plan;
  plan.identity = {identity.request_uid(), identity.mm_item_index()};
  plan.report_endpoint = proto_plan.report_endpoint();
  proto_to_embedding_tensor_layout(proto_plan.tensor(), &plan.tensor);
  const auto bytes = plan.tensor.nbytes();
  if (!bytes) {
    return std::nullopt;
  }
  plan.remaining_budget =
      std::chrono::milliseconds(proto_plan.remaining_budget_ms());
  plan.targets.reserve(proto_plan.targets_size());
  for (const auto& proto_target : proto_plan.targets()) {
    auto target = proto_to_embedding_write_target(proto_target);
    if (!is_valid_target_range(target, static_cast<uint64_t>(*bytes)) ||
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
    reports.emplace_back(EmbeddingTargetReport{
        .identity = {identity.request_uid(), identity.mm_item_index()},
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
    acks.emplace_back(EmbeddingTargetAck{
        .identity = {identity.request_uid(), identity.mm_item_index()},
        .rank = proto_ack.rank(),
        .write_state = proto_to_target_write_state(proto_ack.write_state())});
  }
  return acks;
}

void embedding_receive_item_to_proto(const EmbeddingTensorSpec& spec,
                                     uint32_t mm_item_index,
                                     proto::EmbeddingReceiveTensor* tensor) {
  embedding_tensor_layout_to_proto(spec, tensor->mutable_tensor());
  tensor->set_mm_item_index(mm_item_index);
}

std::optional<std::vector<EmbeddingItemDescriptor>>
proto_to_embedding_receive_items(
    const proto::PrepareEmbeddingReceiveRequest& request) {
  std::vector<EmbeddingItemDescriptor> items;
  items.reserve(request.tensors_size());
  for (const auto& tensor : request.tensors()) {
    if (!tensor.has_mm_item_index()) {
      return std::nullopt;
    }
    EmbeddingItemDescriptor item;
    proto_to_embedding_tensor_layout(tensor.tensor(), &item.tensor);
    item.mm_item_index = tensor.mm_item_index();
    items.emplace_back(std::move(item));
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
                                       const EmbeddingTensorSpec& spec,
                                       uint32_t rank) {
  const auto bytes = spec.nbytes();
  return bytes && target.rank == rank &&
         is_valid_target_range(target, static_cast<uint64_t>(*bytes)) &&
         target.address % RegisteredSlabPool::kAlignment == 0;
}

}  // namespace xllm
