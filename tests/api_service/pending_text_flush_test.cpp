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

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "api_service/stream_output_parser.h"
#include "api_service/utils.h"
#include "core/common/types.h"
#include "function_call/function_call_parser.h"

namespace xllm {
namespace {

std::vector<JsonTool> weather_tools() {
  return {JsonTool("function",
                   JsonFunction("get_current_weather",
                                "",
                                nlohmann::json::object()))};
}

std::shared_ptr<StreamOutputParser> make_qwen3_coder_parser(
    const std::vector<JsonTool>& tools) {
  return std::make_shared<StreamOutputParser>(tools, "qwen3_coder", "", false);
}

// Records every chunk the finish branch hands to the client, in order.
struct ChunkRecorder {
  std::vector<std::string> events;

  api_service::SendFunc tool_args_sink() {
    return [this](const std::string& arguments, int tool_index) {
      events.push_back("tool_args[" + std::to_string(tool_index) + "]:" +
                       arguments);
      return true;
    };
  }

  api_service::SendFunc text_sink() {
    return [this](const std::string& text, int) {
      events.push_back("text:" + text);
      return true;
    };
  }
};

TEST(PendingTextFlushTest, NullStreamParserYieldsNoPendingText) {
  EXPECT_TRUE(api_service::take_pending_tool_parser_text(nullptr, 0).empty());
  EXPECT_TRUE(api_service::take_pending_tool_parser_text(nullptr, 3).empty());

  ChunkRecorder recorder;
  EXPECT_TRUE(api_service::flush_tool_output_before_pending_text(
      nullptr, 0, recorder.tool_args_sink(), recorder.text_sink()));
  EXPECT_TRUE(recorder.events.empty());
}

TEST(PendingTextFlushTest, MissingParserFormatYieldsNoPendingText) {
  StreamOutputParser parser({}, "", "", false);
  EXPECT_EQ(parser.get_tool_call_parser(0), nullptr);
  EXPECT_TRUE(api_service::take_pending_tool_parser_text(&parser, 0).empty());
}

TEST(PendingTextFlushTest, DisabledToolParserYieldsNoPendingText) {
  // qwen3_coder parses tool calls only, so without tools the parser stays off
  // even though a format was configured.
  StreamOutputParser parser({}, "qwen3_coder", "", false);
  EXPECT_FALSE(parser.is_tool_call());
  EXPECT_EQ(parser.get_tool_call_parser(0), nullptr);
  EXPECT_TRUE(api_service::take_pending_tool_parser_text(&parser, 0).empty());
}

TEST(PendingTextFlushTest, DetectorWithoutPendingSupportYieldsNoText) {
  auto parser = std::make_shared<StreamOutputParser>(
      weather_tools(), "deepseekv3", "", false);
  ASSERT_NE(parser->get_tool_call_parser(0), nullptr);
  parser->get_tool_call_parser(0)->parse_streaming_increment("plain answer");
  EXPECT_TRUE(
      api_service::take_pending_tool_parser_text(parser.get(), 0).empty());
}

TEST(PendingTextFlushTest, OutOfRangeIndexYieldsNoPendingText) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  parser->get_tool_call_parser(0)->parse_streaming_increment("tail \074fun");

  EXPECT_TRUE(api_service::take_pending_tool_parser_text(parser.get(), 5)
                  .empty());
  // Probing an unseen index must not disturb the buffered text of index 0.
  EXPECT_EQ(api_service::take_pending_tool_parser_text(parser.get(), 0),
            "\074fun");
}

TEST(PendingTextFlushTest, StreamEndingWithTagPrefixFlushesBeforeFinish) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  const std::string response = "Boston is sunny. \074fun";

  std::string streamed;
  for (size_t offset = 0; offset < response.size(); ++offset) {
    streamed += parser->get_tool_call_parser(0)
                    ->parse_streaming_increment(response.substr(offset, 1))
                    .normal_text;
  }
  EXPECT_EQ(streamed, "Boston is sunny. ");

  ChunkRecorder recorder;
  ASSERT_TRUE(api_service::flush_tool_output_before_pending_text(
      parser, 0, recorder.tool_args_sink(), recorder.text_sink()));
  recorder.events.push_back("finish:stop");

  EXPECT_EQ(recorder.events,
            (std::vector<std::string>{"text:\074fun", "finish:stop"}));
  // Nothing is lost: streamed deltas plus the flushed suffix rebuild the reply.
  EXPECT_EQ(streamed + "\074fun", response);
}

TEST(PendingTextFlushTest, RepeatedFlushDoesNotRepeatPendingText) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  parser->get_tool_call_parser(0)->parse_streaming_increment("tail \074fun");

  ChunkRecorder recorder;
  const auto send_tool_args = recorder.tool_args_sink();
  const auto send_text = recorder.text_sink();
  ASSERT_TRUE(api_service::flush_tool_output_before_pending_text(
      parser, 0, send_tool_args, send_text));
  ASSERT_TRUE(api_service::flush_tool_output_before_pending_text(
      parser, 0, send_tool_args, send_text));

  EXPECT_EQ(recorder.events, (std::vector<std::string>{"text:\074fun"}));
}

TEST(PendingTextFlushTest, OpenToolCallKeepsPendingTextBuffered) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  parser->get_tool_call_parser(0)->parse_streaming_increment(
      "\074tool_call\076\074function=get_current_weather\076"
      "\074parameter=location\076Bos");
  parser->set_has_tool_call(0, true);

  ChunkRecorder recorder;
  ASSERT_TRUE(api_service::flush_tool_output_before_pending_text(
      parser, 0, recorder.tool_args_sink(), recorder.text_sink()));

  // Text that may still belong to the tool call must not surface as a text
  // delta; tool argument deltas are the only permitted output here.
  EXPECT_EQ(std::count_if(recorder.events.begin(),
                          recorder.events.end(),
                          [](const std::string& event) {
                            return event.rfind("text:", 0) == 0;
                          }),
            0);
}

TEST(PendingTextFlushTest, ToolArgsAreEmittedBeforePendingText) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  parser->get_tool_call_parser(0)->parse_streaming_increment("tail \074fun");

  auto* detector = parser->get_tool_call_parser(0)->get_detector();
  ASSERT_NE(detector, nullptr);
  detector->prev_tool_call_arr_.clear();
  detector->streamed_args_for_tool_.clear();
  detector->prev_tool_call_arr_.push_back(
      std::unordered_map<std::string, std::string>{
          {"arguments", R"({"location":"Boston"})"}});
  detector->streamed_args_for_tool_.push_back(R"({"location":)");
  parser->set_has_tool_call(0, true);

  ChunkRecorder recorder;
  ASSERT_TRUE(api_service::flush_tool_output_before_pending_text(
      parser, 0, recorder.tool_args_sink(), recorder.text_sink()));
  recorder.events.push_back("finish:tool_calls");

  EXPECT_EQ(recorder.events,
            (std::vector<std::string>{R"(tool_args[0]:"Boston"})",
                                     "text:\074fun",
                                     "finish:tool_calls"}));
}

TEST(PendingTextFlushTest, FailingToolArgsSinkAbortsBeforePendingText) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  parser->get_tool_call_parser(0)->parse_streaming_increment("tail \074fun");

  auto* detector = parser->get_tool_call_parser(0)->get_detector();
  ASSERT_NE(detector, nullptr);
  detector->prev_tool_call_arr_.clear();
  detector->streamed_args_for_tool_.clear();
  detector->prev_tool_call_arr_.push_back(
      std::unordered_map<std::string, std::string>{{"arguments", "{}"}});
  detector->streamed_args_for_tool_.push_back("");
  parser->set_has_tool_call(0, true);

  std::vector<std::string> events;
  auto failing_tool_args = [&events](const std::string&, int) {
    events.push_back("tool_args_failed");
    return false;
  };
  auto send_text = [&events](const std::string& text, int) {
    events.push_back("text:" + text);
    return true;
  };

  EXPECT_FALSE(api_service::flush_tool_output_before_pending_text(
      parser, 0, failing_tool_args, send_text));
  EXPECT_EQ(events, (std::vector<std::string>{"tool_args_failed"}));
  // tool_args are only read, never consumed, so an aborted flush leaves the
  // buffer untouched. Pending text is still emitted exactly once per stream.
  EXPECT_EQ(api_service::take_pending_tool_parser_text(parser.get(), 0),
            "\074fun");
}

// Every write failure in the chat/anthropic services is terminal: the callback
// returns false and the request ends. Consuming the pending text on a failed
// send therefore loses nothing, and it keeps the stronger invariant that a
// stream can never emit the same text twice.
TEST(PendingTextFlushTest, FailingTextSinkAbortsAndConsumesPendingText) {
  auto parser = make_qwen3_coder_parser(weather_tools());
  parser->get_tool_call_parser(0)->parse_streaming_increment("tail \074fun");

  std::vector<std::string> events;
  auto send_tool_args = [&events](const std::string&, int) {
    events.push_back("tool_args");
    return true;
  };
  auto failing_text = [&events](const std::string& text, int) {
    events.push_back("text_failed:" + text);
    return false;
  };

  EXPECT_FALSE(api_service::flush_tool_output_before_pending_text(
      parser, 0, send_tool_args, failing_text));
  EXPECT_EQ(events, (std::vector<std::string>{"text_failed:\074fun"}));
  EXPECT_TRUE(api_service::take_pending_tool_parser_text(parser.get(), 0)
                  .empty());
}

}  // namespace
}  // namespace xllm
