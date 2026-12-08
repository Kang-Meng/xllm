/* Copyright 2025-2026 The xLLM Authors.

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

#include <string>
#include <string_view>

namespace xllm {

// Preserve whitespace-delimited fields and comma-delimited lists. Escape the
// escape character too, so a literal backslash cannot impersonate an escape.
inline void append_log_field(std::string& out, std::string_view value) {
  size_t start = 0;
  for (size_t i = 0; i < value.size(); ++i) {
    const unsigned char ch = value[i];
    if (ch > ' ' && ch != ',' && ch != '\\' && ch != 0x7f) {
      continue;
    }
    out.append(value.substr(start, i - start));
    const char escaped[] = {'\\',
                            static_cast<char>('0' + (ch >> 6)),
                            static_cast<char>('0' + ((ch >> 3) & 7)),
                            static_cast<char>('0' + (ch & 7))};
    out.append(escaped, sizeof(escaped));
    start = i + 1;
  }
  out.append(value.substr(start));
}

inline std::string encode_log_field(std::string_view value) {
  std::string encoded;
  append_log_field(encoded, value);
  return encoded;
}

}  // namespace xllm
