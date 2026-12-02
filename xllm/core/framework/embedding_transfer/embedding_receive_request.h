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

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "core/framework/multimodal/embedding_span.h"

namespace xllm {

struct EmbeddingReceiveSource;

// Remote encoder outputs one request receives: the ingress-validated source
// manifest and the prompt spans the sources fill. They are read, stored and
// handed on together, so no layer can drop part of them.
//
// The lifetime of the receive is not part of this struct: Prefill owns it and
// supplies it when it builds the coordinator.
struct EmbeddingReceiveRequest {
  // Shared with the request state. Null means everything is local; ingress
  // stores a manifest only for prompts that carry embedding sources, so a
  // present manifest is never empty.
  std::shared_ptr<const std::vector<EmbeddingReceiveSource>> sources;
  // Sorted, nonoverlapping prompt spans of `sources`, validated at ingress.
  // Present only when the scheduler admits the request per span; absent means
  // prefill waits for every item. This is the single place the granularity is
  // decided, so no layer passes a second copy.
  std::optional<std::vector<EmbeddingSpan>> spans;
};

// True when the prompt receives remote encoder outputs instead of processing
// local media. Every producer and consumer decides this through the same query
// so the null-or-non-empty invariant of `sources` stays in one place.
inline bool has_remote_embeddings(const EmbeddingReceiveRequest& request) {
  return request.sources != nullptr;
}

}  // namespace xllm
