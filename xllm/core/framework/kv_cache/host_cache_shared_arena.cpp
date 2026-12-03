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

#include "framework/kv_cache/host_cache_shared_arena.h"

#include <fcntl.h>
#include <glog/logging.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>

namespace xllm {
namespace {

constexpr uint64_t kCanonicalArenaMagic = 0x584C4C4D48434101ULL;
constexpr auto kAttachTimeout = std::chrono::seconds(120);
constexpr auto kAttachPoll = std::chrono::milliseconds(10);

struct CanonicalArenaHeader {
  uint64_t magic;
  uint64_t payload_bytes;
  uint64_t layout_hash;
  int32_t local_world_size;
};

uint64_t hash_key(const std::string& key) {
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char value : key) {
    hash ^= static_cast<uint64_t>(value);
    hash *= 1099511628211ULL;
  }
  return hash;
}

void lock_pages(void* address, size_t bytes) {
  PCHECK(mlock(address, bytes) == 0)
      << "mlock failed. Run: ulimit -l unlimited";
}

}  // namespace

size_t HostCacheSharedArena::tensor_bytes(const std::vector<int64_t>& dims,
                                          torch::ScalarType dtype) {
  size_t elements = 1;
  for (int64_t dim : dims) {
    CHECK_GT(dim, 0);
    const size_t size = static_cast<size_t>(dim);
    CHECK_LE(elements, std::numeric_limits<size_t>::max() / size);
    elements *= size;
  }
  const size_t element_size = static_cast<size_t>(torch::elementSize(dtype));
  CHECK_GT(element_size, static_cast<size_t>(0));
  CHECK_LE(elements, std::numeric_limits<size_t>::max() / element_size);
  return elements * element_size;
}

size_t HostCacheSharedArena::allocation_bytes(size_t bytes_per_block,
                                              size_t blocks) {
  const long page_size = sysconf(_SC_PAGESIZE);
  CHECK_GT(page_size, 0);
  const size_t page = static_cast<size_t>(page_size);
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  if (blocks != 0 && bytes_per_block > (kMax - (page - 1)) / blocks) {
    return kMax;
  }
  const size_t bytes = bytes_per_block * blocks;
  return ((bytes + (page - 1)) / page) * page;
}

HostCacheSharedArena::HostCacheSharedArena(std::string instance_key,
                                           int32_t local_rank,
                                           int32_t local_world_size,
                                           size_t bytes,
                                           std::string layout_signature)
    : local_rank_(local_rank),
      payload_bytes_(allocation_bytes(bytes, /*blocks=*/1)) {
  CHECK(!instance_key.empty());
  CHECK_GE(local_rank, 0);
  CHECK_GT(local_world_size, 0);
  CHECK_LT(local_rank, local_world_size);
  CHECK(local_rank != 0 || payload_bytes_ > 0);
  CHECK(!layout_signature.empty());
  const size_t header_bytes =
      allocation_bytes(sizeof(CanonicalArenaHeader), /*blocks=*/1);
  CHECK_LE(payload_bytes_, std::numeric_limits<size_t>::max() - header_bytes);
  mapping_bytes_ = header_bytes + payload_bytes_;
  CHECK_LE(mapping_bytes_,
           static_cast<size_t>(std::numeric_limits<off_t>::max()));
  shm_name_ = "/xllm_host_cache_" + std::to_string(hash_key(instance_key));

  if (local_rank_ == 0) {
    struct statvfs space{};
    PCHECK(statvfs("/dev/shm", &space) == 0);
    const uint64_t available =
        static_cast<uint64_t>(space.f_bavail) * space.f_frsize;
    CHECK_GT(available, mapping_bytes_)
        << "Insufficient /dev/shm for Host cache";
    fd_ = shm_open(shm_name_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
  }
  const bool creator = fd_ >= 0;
  const auto deadline = std::chrono::steady_clock::now() + kAttachTimeout;
  if (!creator) {
    CHECK_NE(local_rank_, 0)
        << "Failed to create canonical host cache " << shm_name_ << ": "
        << std::strerror(errno)
        << ". Remove a stale segment only after all previous workers exit.";
    do {
      fd_ = shm_open(shm_name_.c_str(), O_RDWR, 0600);
      if (fd_ >= 0) {
        break;
      }
      CHECK_EQ(errno, ENOENT)
          << "shm_open attach failed: " << std::strerror(errno);
      std::this_thread::sleep_for(kAttachPoll);
    } while (std::chrono::steady_clock::now() < deadline);
    CHECK_GE(fd_, 0) << "Timed out waiting for canonical host cache "
                     << shm_name_;
  }
  if (creator) {
    PCHECK(flock(fd_, LOCK_EX) == 0);
    CHECK_EQ(ftruncate(fd_, static_cast<off_t>(mapping_bytes_)), 0)
        << "ftruncate failed: " << std::strerror(errno);
  } else {
    struct stat status{};
    do {
      CHECK_EQ(fstat(fd_, &status), 0);
      if (status.st_size > static_cast<off_t>(header_bytes)) {
        break;
      }
      std::this_thread::sleep_for(kAttachPoll);
    } while (std::chrono::steady_clock::now() < deadline);
    PCHECK(flock(fd_, LOCK_SH) == 0);
    PCHECK(fstat(fd_, &status) == 0);
    CHECK_GT(status.st_size, static_cast<off_t>(header_bytes))
        << "Shared Host cache creator did not publish its mapping.";
    mapping_bytes_ = static_cast<size_t>(status.st_size);
    CHECK_GT(status.st_nlink, 0U)
        << "Canonical host cache was removed before this worker attached.";
  }

  mapping_ =
      mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
  CHECK_NE(mapping_, MAP_FAILED) << "mmap failed: " << std::strerror(errno);
  CanonicalArenaHeader header{};
  const uint64_t layout_hash = hash_key(layout_signature);
  if (creator) {
    header.magic = kCanonicalArenaMagic;
    header.payload_bytes = payload_bytes_;
    header.layout_hash = layout_hash;
    header.local_world_size = local_world_size;
    std::memcpy(mapping_, &header, sizeof(header));
    PCHECK(flock(fd_, LOCK_SH) == 0);
  } else {
    std::memcpy(&header, mapping_, sizeof(header));
    CHECK_EQ(header.magic, kCanonicalArenaMagic);
    CHECK_EQ(header.payload_bytes, mapping_bytes_ - header_bytes);
    if (bytes > 0) {
      CHECK_EQ(header.payload_bytes, payload_bytes_);
    }
    payload_bytes_ = static_cast<size_t>(header.payload_bytes);
    CHECK_EQ(header.local_world_size, local_world_size);
    CHECK_EQ(header.layout_hash, layout_hash)
        << "Local workers planned different canonical Host cache layouts.";
  }
  payload_ = static_cast<char*>(mapping_) + header_bytes;
  if (local_rank_ == 0) {
    lock_pages(payload_, payload_bytes_);
  }
}

HostCacheSharedArena::~HostCacheSharedArena() {
  if (mapping_ != nullptr && mapping_ != MAP_FAILED) {
    munmap(mapping_, mapping_bytes_);
  }
  if (fd_ >= 0) {
    if (flock(fd_, LOCK_UN) != 0) {
      PLOG(ERROR) << "Cannot release canonical host cache lock";
    } else if (flock(fd_, LOCK_EX | LOCK_NB) == 0) {
      struct stat status{};
      if (fstat(fd_, &status) != 0) {
        PLOG(ERROR) << "Cannot check canonical host cache link count";
      } else if (status.st_nlink != 0 && shm_unlink(shm_name_.c_str()) != 0 &&
                 errno != ENOENT) {
        PLOG(ERROR) << "Cannot unlink canonical host cache " << shm_name_;
      }
    }
    close(fd_);
  }
}

size_t HostCacheSharedArena::allocation_bytes(const std::vector<int64_t>& dims,
                                              torch::ScalarType dtype) {
  return allocation_bytes(tensor_bytes(dims, dtype), /*blocks=*/1);
}

torch::Tensor HostCacheSharedArena::allocate(const std::vector<int64_t>& dims,
                                             torch::ScalarType dtype) {
  const size_t bytes = allocation_bytes(dims, dtype);
  CHECK_LE(offset_, payload_bytes_);
  CHECK_LE(bytes, payload_bytes_ - offset_)
      << "Shared host cache payload is too small.";
  void* data = static_cast<char*>(payload_) + offset_;
  offset_ += bytes;
  if (local_rank_ != 0) {
    lock_pages(data, bytes);
  }
  torch::Tensor tensor = torch::from_blob(
      data, dims, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
  CHECK(tensor.is_contiguous());
  return tensor;
}

}  // namespace xllm
