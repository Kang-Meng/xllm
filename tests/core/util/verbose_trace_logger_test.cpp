/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/util/verbose_trace_logger.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

namespace xllm {
namespace {

TEST(VerboseTraceLoggerTest, FlushesQueuedEntryOnShutdown) {
  const std::filesystem::path log_path =
      std::filesystem::temp_directory_path() /
      ("xllm_verbose_trace_logger_test_" + std::to_string(getpid()) + ".log");
  std::error_code ec;
  std::filesystem::remove(log_path, ec);

  VerboseTraceLogger& logger = VerboseTraceLogger::get_instance();
  logger.initialize(/*enabled=*/true,
                    log_path.string(),
                    /*max_size_mb=*/1,
                    /*max_files=*/1);
  EXPECT_FALSE(logger.take_batch_log_slot());
  logger.log("event=test_entry");
  logger.shutdown();

  std::ifstream log_file(log_path);
  std::string line;
  ASSERT_TRUE(std::getline(log_file, line));
  EXPECT_NE(line.find("event=test_entry"), std::string::npos);

  log_file.close();
  std::filesystem::remove(log_path, ec);
}

TEST(VerboseTraceLoggerTest, LimitsPhysicalBatchesAndRotatesIncludingActive) {
  const auto path = std::filesystem::temp_directory_path() /
                    ("xllm_batch_rotation_" + std::to_string(getpid()));
  std::filesystem::create_directory(path);
  auto& logger = VerboseTraceLogger::get_instance();
  logger.initialize(true, (path / "trace.log").string(), 1, 2, 1);
  EXPECT_TRUE(logger.take_batch_log_slot());
  EXPECT_FALSE(logger.take_batch_log_slot());
  // Force three rotations and verify the active writer still accepts entries.
  const std::string entry(600 * 1024, 'x');
  for (int32_t i = 0; i < 4; ++i) {
    logger.log(entry);
  }
  logger.log("last-entry");
  logger.shutdown();
  EXPECT_TRUE(std::filesystem::exists(path / "trace.1.log"));
  EXPECT_FALSE(std::filesystem::exists(path / "trace.2.log"));
  std::ifstream active(path / "trace.log");
  std::string line;
  std::getline(active, line);
  std::getline(active, line);
  EXPECT_NE(line.find("last-entry"), std::string::npos);
  active.close();
  std::filesystem::remove(path / "trace.log");
  std::filesystem::remove(path / "trace.1.log");
  std::filesystem::remove(path);
}

TEST(VerboseTraceLogPathTest, SingleRankPreservesConfiguredPath) {
  EXPECT_EQ(resolve_verbose_trace_log_path(
                "log/verbose_trace.log", /*nnodes=*/1, /*node_rank=*/0),
            "log/verbose_trace.log");
}

TEST(VerboseTraceLogPathTest, MultiRankInsertsRankBeforeLastExtension) {
  EXPECT_EQ(resolve_verbose_trace_log_path(
                "log.v1/verbose.trace.log", /*nnodes=*/4, /*node_rank=*/2),
            "log.v1/verbose.trace_rank_2.log");
}

TEST(VerboseTraceLogPathTest, MultiRankSuffixesRankZero) {
  EXPECT_EQ(resolve_verbose_trace_log_path(
                "log/verbose_trace.log", /*nnodes=*/4, /*node_rank=*/0),
            "log/verbose_trace_rank_0.log");
}

TEST(VerboseTraceLogPathTest, MultiRankAppendsRankWithoutExtension) {
  EXPECT_EQ(resolve_verbose_trace_log_path(
                "log/verbose_trace", /*nnodes=*/4, /*node_rank=*/3),
            "log/verbose_trace_rank_3");
}

TEST(VerboseTraceLogPathTest, EmptyPathRemainsEmpty) {
  EXPECT_TRUE(resolve_verbose_trace_log_path("", /*nnodes=*/4, /*node_rank=*/1)
                  .empty());
}

}  // namespace
}  // namespace xllm
