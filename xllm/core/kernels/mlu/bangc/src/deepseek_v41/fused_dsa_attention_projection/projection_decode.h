/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 */
#pragma once

#include "kernels/mlu/bangc/src/deepseek_v41/fused_dsa_attention_projection/projection.h"

namespace xllm::kernel::mlu::bangc::projection {

constexpr int32_t kDecodeClusters = 8;
constexpr int32_t kMaxDecodeM = 256;

struct DecodeSubTile {
  int32_t seg;
  int32_t col0;
  int32_t width;  // <= 256, multiple of 64
};

// Every cluster executes exactly ONE K-loop over 1 or 2 sub-tiles (even when
// straddling segments on c=2), loading X once and halving barriers.
struct DecodeClusterPlan {
  int32_t nsub;  // 1 or 2
  int32_t total_w;
  DecodeSubTile sub[2];
  // Per-IPU (split_n=4) ownership for Hybrid path: each IPU owns 1 contiguous
  // slice within a single segment (verified for all c=0/1/2 plans).
  int32_t ipu_seg[4];
  int32_t ipu_col0[4];
  int32_t ipu_w[4];         // 0, 64, or 128
  int32_t ipu_sram_off[4];  // row offset in sram_b_even
  // Overflow blocks (block 1 of any 128-col IPU) for odd K-step MPU staging:
  int32_t extra_cnt;  // 0, 1, or 2
  int32_t extra_ipu[2];
  int32_t extra_seg[2];
  int32_t extra_col0[2];
};

struct DecodeTiling {
  int32_t bn;
  DecodeClusterPlan plan[kDecodeClusters];
};

struct DecodeParams {
  const void* x;
  int32_t m;
  int32_t n_total;
  int32_t nseg;
  Segment seg[kMaxSegments];
  DecodeTiling tiling;
  NormParams norm;
};

int32_t launch_decode(const ProjectionArgs& args, cnrtQueue_t queue);

}  // namespace xllm::kernel::mlu::bangc::projection
