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

#include "api_service/mm_service_utils.h"

#include <google/protobuf/util/json_util.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "api_service/completion_json_parser.h"
#include "common.pb.h"
#include "completion.pb.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_data.h"
#include "multimodal.pb.h"

namespace xllm::mm_service_utils {
namespace {

TEST(MMServiceUtilsTest, AppendsPayloadAndTracksOffsets) {
  std::string payload;
  proto::BinaryRef first;
  proto::BinaryRef second;

  append_binary_payload("audio", first, payload);
  append_binary_payload("video", second, payload);

  EXPECT_EQ(first.offset(), 0u);
  EXPECT_EQ(first.length(), 5u);
  EXPECT_EQ(second.offset(), 5u);
  EXPECT_EQ(second.length(), 5u);
  EXPECT_EQ(payload, "audiovideo");
}

TEST(MMServiceUtilsTest, SupportsEmptyPayloadEntry) {
  std::string payload = "prefix";
  proto::BinaryRef binary_ref;

  append_binary_payload("", binary_ref, payload);

  EXPECT_EQ(binary_ref.offset(), 6u);
  EXPECT_EQ(binary_ref.length(), 0u);
  EXPECT_EQ(payload, "prefix");
}

TEST(MMServiceUtilsTest, FillsBase64MediaSource) {
  proto::MediaSource source;
  source.mutable_binary()->set_length(1);
  std::string payload;

  fill_media_source("media", "audio", false, source, payload);

  EXPECT_EQ(source.type(), "base64");
  EXPECT_EQ(source.name(), "audio");
  EXPECT_EQ(source.base64(), "bWVkaWE=");
  EXPECT_FALSE(source.has_binary());
  EXPECT_TRUE(payload.empty());
}

TEST(MMServiceUtilsTest, FillsBinaryMediaSource) {
  proto::MediaSource source;
  source.set_base64("stale");
  std::string payload = "prefix";

  fill_media_source("media", "video", true, source, payload);

  EXPECT_EQ(source.type(), "binary");
  EXPECT_EQ(source.name(), "video");
  ASSERT_TRUE(source.has_binary());
  EXPECT_EQ(source.binary().offset(), 6u);
  EXPECT_EQ(source.binary().length(), 5u);
  EXPECT_TRUE(source.base64().empty());
  EXPECT_EQ(payload, "prefixmedia");
}

TEST(MMServiceUtilsTest, RejectsInvalidMessageContentType) {
  proto::MMChatRequest request;
  proto::MMInputData* content = request.add_messages()->add_content();
  content->set_type("invalid");
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(), "message content type is invalid.");
}

TEST(MMServiceUtilsTest, RejectsMessageExceedingMediaLimit) {
  proto::MMChatRequest request;
  proto::MMChatMessage* message = request.add_messages();
  proto::MMInputData* image = message->add_content();
  image->set_type("image_url");
  image->mutable_image_url()->set_url("image");
  proto::MMInputData* video = message->add_content();
  video->set_type("video_url");
  video->mutable_video_url()->set_url("video");
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(),
            "Number of media items in a single message exceeds the allowed "
            "media limit.");
}

TEST(MMServiceUtilsTest, PreservesRequestStrings) {
  proto::MMChatRequest request;
  proto::MMChatMessage* message = request.add_messages();
  message->set_role("user");
  const std::string payload(4096, 'x');
  proto::MMInputData* text = message->add_content();
  text->set_type("text");
  text->set_text(payload);
  proto::MMInputData* image = message->add_content();
  image->set_type("image_url");
  image->mutable_image_url()->set_url(payload);
  (*image->mutable_image_url()->mutable_headers())["key"] = "image";
  proto::MMInputData* video = message->add_content();
  video->set_type("video_url");
  video->mutable_video_url()->set_url(payload);
  (*video->mutable_video_url()->mutable_headers())["key"] = "video";
  proto::MMInputData* audio = message->add_content();
  audio->set_type("audio_url");
  audio->mutable_audio_url()->set_url(payload);
  (*audio->mutable_audio_url()->mutable_headers())["key"] = "audio";
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/3);
  ASSERT_TRUE(status.ok());
  ASSERT_TRUE(text->has_text());
  EXPECT_EQ(text->text(), payload);
  EXPECT_EQ(image->image_url().url(), payload);
  EXPECT_EQ(video->video_url().url(), payload);
  EXPECT_EQ(audio->audio_url().url(), payload);
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_EQ(messages.front().role, "user");
  const auto& contents = std::get<MMContentVec>(messages.front().content);
  ASSERT_EQ(contents.size(), 4u);
  EXPECT_EQ(contents[0].text, payload);
  EXPECT_EQ(contents[1].image_url.url, payload);
  EXPECT_EQ(contents[2].video_url.url, payload);
  EXPECT_EQ(contents[3].audio_url.url, payload);
  EXPECT_EQ(contents[1].image_url.headers.at("key"), "image");
  EXPECT_EQ(contents[2].video_url.headers.at("key"), "video");
  EXPECT_EQ(contents[3].audio_url.headers.at("key"), "audio");
}

TEST(MMServiceUtilsTest, PreservesTextOnValidationFailure) {
  proto::MMChatRequest request;
  proto::MMChatMessage* message = request.add_messages();
  proto::MMInputData* text = message->add_content();
  text->set_type("text");
  const std::string payload(4096, 'x');
  text->set_text(payload);
  message->add_content()->set_type("invalid");
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_TRUE(text->has_text());
  EXPECT_EQ(text->text(), payload);
}

TEST(MMServiceUtilsTest, PreservesReasoningContentAndToolCallHistory) {
  proto::MMChatRequest request;

  proto::MMChatMessage* user_msg = request.add_messages();
  user_msg->set_role("user");
  proto::MMInputData* image = user_msg->add_content();
  image->set_type("image_url");
  image->mutable_image_url()->set_url("data:image/png;base64,AA==");
  proto::MMInputData* user_text = user_msg->add_content();
  user_text->set_type("text");
  user_text->set_text("check weather");

  proto::MMChatMessage* assistant_msg = request.add_messages();
  assistant_msg->set_role("assistant");
  assistant_msg->set_reasoning_content("Need to call weather tool first.");
  proto::ToolCall* tool_call = assistant_msg->add_tool_calls();
  tool_call->set_id("call_1");
  tool_call->set_type("function");
  tool_call->mutable_function()->set_name("get_weather");
  tool_call->mutable_function()->set_arguments(R"({"city":"Beijing"})");

  proto::MMChatMessage* tool_msg = request.add_messages();
  tool_msg->set_role("tool");
  tool_msg->set_tool_call_id("call_1");
  proto::MMInputData* tool_text = tool_msg->add_content();
  tool_text->set_type("text");
  tool_text->set_text(R"({"temp":22})");

  std::vector<Message> messages;
  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/4);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(messages.size(), 3u);

  EXPECT_FALSE(messages[0].reasoning_content.has_value());
  ASSERT_TRUE(messages[1].reasoning_content.has_value());
  EXPECT_EQ(messages[1].reasoning_content.value(),
            "Need to call weather tool first.");
  ASSERT_TRUE(messages[1].tool_calls.has_value());
  ASSERT_EQ(messages[1].tool_calls->size(), 1u);
  EXPECT_EQ(messages[1].tool_calls->front().id, "call_1");
  EXPECT_EQ(messages[1].tool_calls->front().function.name, "get_weather");
  EXPECT_EQ(messages[1].tool_calls->front().function.arguments,
            R"({"city":"Beijing"})");

  EXPECT_FALSE(messages[2].reasoning_content.has_value());
  ASSERT_TRUE(messages[2].tool_call_id.has_value());
  EXPECT_EQ(messages[2].tool_call_id.value(), "call_1");
}

TEST(MMServiceUtilsTest, DecodesEmbeddingSourcesFromPreparedCompletion) {
  proto::CompletionRequest request;
  request.mutable_routing()->set_prefill_name("prefill");
  auto* prompt = request.mutable_multimodal_prompt();
  prompt->add_token_ids(42);
  prompt->set_model_revision("rev-1");
  auto* metadata = prompt->mutable_mm_data();
  metadata->set_is_item_vec(true);
  metadata->set_type(MMType::IMAGE);
  auto* item = metadata->add_items();
  item->set_type(MMType::IMAGE);
  item->set_mm_item_index(7);
  const XXH3Key image_hash = hash_string("image");
  item->mutable_state()->set_schedule_data_key(image_hash.data,
                                               sizeof(image_hash.data));
  item->mutable_state()->set_mm_token_num(1);
  item->mutable_state()->set_token_pos_length(1);
  auto* source = prompt->add_sources();
  source->set_mm_item_index(7);
  source->set_endpoint("encoder:1234");

  std::string json;
  ASSERT_TRUE(google::protobuf::util::MessageToJsonString(request, &json).ok());
  auto [status, prepared] = preprocess_completion_prompt(json);
  ASSERT_TRUE(status.ok()) << status.message();
  proto::CompletionRequest decoded;
  ASSERT_TRUE(
      google::protobuf::util::JsonStringToMessage(prepared, &decoded).ok());
  PreparedMultimodalInput input;
  const auto decode = [&](bool can_receive_embeddings) {
    return decode_multimodal_prompt(
        decoded,
        MultimodalPromptContext{
            .local_instance_name = "prefill",
            .image_limit = 1,
            .registered_model_revision = "rev-1",
            .can_receive_embeddings = can_receive_embeddings},
        input);
  };
  EXPECT_EQ(decode(/*can_receive_embeddings=*/false).code(),
            StatusCode::INVALID_ARGUMENT);
  // Rows come from the item's mm_token_num; the worker owns the row layout.
  ASSERT_TRUE(decode(/*can_receive_embeddings=*/true).ok());
  EXPECT_EQ(input.token_ids, std::vector<int32_t>{42});
  EXPECT_TRUE(input.media.empty());
  ASSERT_TRUE(input.embedding_receive.sources);
  ASSERT_EQ(input.embedding_receive.sources->size(), 1u);
  EXPECT_EQ(input.embedding_receive.sources->front().endpoint, "encoder:1234");
  const auto& descriptor = input.embedding_receive.sources->front();
  EXPECT_EQ(descriptor.mm_item_index, 7u);
  EXPECT_EQ(descriptor.mm_hash, image_hash);
  EXPECT_EQ(descriptor.rows, 1);
}

}  // namespace
}  // namespace xllm::mm_service_utils
