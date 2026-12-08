/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <glog/logging.h>
#include <torch/torch.h>

#include <optional>
#include <string>
#include <vector>

#include "core/common/types.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/embedding_output.h"
#include "core/framework/request/request_speculative_metrics.h"
#include "core/framework/request/request_timing.h"
#include "core/framework/request/usage.h"
#include "observability.pb.h"

namespace xllm {

struct LogProbData {
  // the text of the token.
  std::string token;
  // the token id.
  int32_t token_id;
  // the log probability of the token.
  float logprob = -9999.0f;
  // whether the token is finished.
  bool finished_token = true;
};

struct LogProb : public LogProbData {
  // the top log probabilities.
  std::optional<std::vector<LogProbData>> top_logprobs;
};

struct SequenceOutput {
  // the index of the sequence in the request.
  size_t index;

  // the generated/delta text.
  // delta text is the text generated since the last response for streaming.
  std::string text;

  torch::Tensor embedding;
  std::optional<EncoderResult> encoder_result;

  // the token ids of the generated text.
  std::vector<int32_t> token_ids;

  // the reason the sequence finished.
  std::optional<std::string> finish_reason;

  // log probabilities of the generated tokens.
  std::optional<std::vector<LogProb>> logprobs;

  // the embeddings of the prompt token
  std::optional<std::vector<float>> embeddings;

  // the embedding of multimodal output
  std::optional<std::vector<EmbeddingOutput>> mm_embeddings;

  // Decoded CTC text and mean confidence (omni-duplex only).
  std::optional<std::string> text_ctc;
  std::optional<float> confidence_ctc;

  // Request-lifetime cumulative snapshot per sequence; one-shot sample slots
  // use 0 or 1. Excludes prompt, drafts and overlap placeholders, but includes
  // confirmed tokens hidden by decoding or stop rules. Internal only.
  uint64_t generated_token_count = 0;

  // Earliest core-output batch timestamp represented by this streaming delta.
  // The API parser uses it when parser-visible content first appears so the
  // metric measures Engine generation time, not response-thread latency.
  std::optional<RequestTiming::TimePoint> core_output_time;

  // HTTP streaming handlers acknowledge each completed sequence delta, so a
  // later write failure does not discard earlier deltas in the same callback.
  // Same-thread receipt; see RequestOutput's callback-scoped contract below.
  mutable bool token_submission_confirmed = false;
};

struct RequestOutput {
  RequestOutput() = default;

  RequestOutput(Status&& _status,
                std::string service_request_id = "",
                std::string target_xservice_addr = "")
      : status(std::move(_status)),
        service_request_id(std::move(service_request_id)),
        target_xservice_addr(std::move(target_xservice_addr)) {}

  void log_request_status() const;

  // the id of the request.
  std::string request_id;

  // the id of the request which generated in xllm service.
  std::string service_request_id;

  // target xllm_service rpc address for this output.
  std::string target_xservice_addr;

  // the prompt text for the request.
  std::optional<std::string> prompt;

  // the status of the request.
  std::optional<Status> status;

  // the output for each sequence in the request.
  std::vector<SequenceOutput> outputs;

  // the statistics for the request.
  std::optional<Usage> usage;

  // Engine-owned decision for whether Service may publish this request's
  // terminal streaming usage chunk. Nullopt means the decision is unknown and
  // must stay absent on the wire so Service can fall back to the original
  // client stream_options.
  std::optional<bool> publish_usage;

  // Complete request-level timing sample, captured after scheduler ownership
  // is finalized. Only successful single-output requests populate this.
  std::optional<RequestTimingSnapshot> timing;

  // Frontend-confirmed visible content boundary. API parsers populate this
  // after reasoning/tool-call text has been separated from ordinary content;
  // it is internal and is never serialized as a raw timestamp.
  std::optional<RequestTiming::TimePoint> first_content_token_time;

  // Engine-clock duration candidate for Service-owned response parsing. A new
  // Service copies this value only when its actual response parser emits
  // ordinary content; absence keeps the older Engine-parser fallback.
  std::optional<double> first_content_candidate_ms;

  // Request-level speculative verify rounds, captured on the same boundary.
  // has_value distinguishes a valid zero-round snapshot from no collector.
  std::optional<RequestSpeculativeMetricsSnapshot> speculative_metrics;

  // whether the request is finished.
  bool finished = false;

  // whether the request is finished on prefill instance, only for stream
  // request in Disagg P/D mode.
  bool finished_on_prefill_instance = false;

  // whether the request is cancelled.
  bool cancelled = false;

  // Optional diagnostic context inherited from the owning request.
  std::optional<proto::RequestObservationContext> observation_context;
  // Terminal snapshot of the owning request's retained scheduler diagnostics.
  std::optional<proto::EngineRequestTrace> engine_trace;

  // Callback-scoped receipts are non-atomic: HTTP writes and accounting reads
  // must run synchronously on the same thread; the payload stays read-only.
  // Custom callbacks use their bool return instead. Internal, not on the wire.
  mutable bool token_submission_tracked = false;
  // The owning Request already counted its one terminal outcome. Front-door
  // failures without a Request continue to use log_request_status().
  bool terminal_status_recorded = false;
};

// Borrow the response so HTTP receipts survive the OutputFunc adapter without
// copying. Callbacks retaining/moving the payload must make their own copy.
// Value-taking callbacks remain valid: std::function copies for them.
// C++ clients must rebuild against this callback signature.
// Return true to continue, false to stop/cancel.
using OutputCallback = std::function<bool(const RequestOutput& output)>;

// Custom batch callbacks intentionally receive a copy: accounting uses their
// aggregate bool, not HTTP per-sequence receipts written into that copy.
using BatchOutputCallback =
    std::function<bool(size_t index, RequestOutput output)>;

}  // namespace xllm
