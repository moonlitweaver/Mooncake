// Copyright 2026 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MOONCAKE_TIMED_SLICE_BATCHER_H
#define MOONCAKE_TIMED_SLICE_BATCHER_H

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace mooncake {

// The owner retains the items' storage until deliver/fail completes them.
// Callbacks must not throw or call stop/destruct on this object. Key/size
// callbacks may run concurrently; deliver runs on one worker, fail may also
// run on producers/stop. No callback runs under the queue mutex.
template <typename Item, typename Key>
class TimedSliceBatcher {
   public:
    struct Options {
        size_t max_slices = 256;
        size_t max_bytes = 16 * 1024 * 1024;
        size_t max_pending_slices = 8192;
        std::chrono::microseconds delay{50};

        bool valid() const {
            return max_slices > 0 && max_bytes > 0 && max_pending_slices > 0 &&
                   delay >= std::chrono::microseconds::zero();
        }
    };

    using KeyFn = std::function<Key(Item)>;
    using SizeFn = std::function<size_t(Item)>;
    using BatchFn = std::function<void(std::vector<Item>)>;

    TimedSliceBatcher(Options options, KeyFn key, SizeFn size, BatchFn deliver,
                      BatchFn fail)
        : options_(options),
          key_(std::move(key)),
          size_(std::move(size)),
          deliver_(std::move(deliver)),
          fail_(std::move(fail)) {
        assert(options_.valid());
        worker_ = std::thread([this] { run(); });
    }

    TimedSliceBatcher(const TimedSliceBatcher&) = delete;
    TimedSliceBatcher& operator=(const TimedSliceBatcher&) = delete;
    ~TimedSliceBatcher() { stop(); }

    // Admission is bounded by the pending-slice cap; large submissions enter
    // in chunks. Returning false means the unadmitted tail was failed by us.
    bool enqueue(std::vector<Item> items) {
        std::vector<Entry> entries;
        entries.reserve(items.size());
        for (auto item : items)
            entries.push_back({item, key_(item), size_(item)});
        size_t offset = 0;
        while (offset < entries.size()) {
            std::unique_lock<std::mutex> lock(mutex_);
            space_.wait(lock, [this] {
                return stopped_ ||
                       pending_.size() < options_.max_pending_slices;
            });
            if (stopped_) {
                lock.unlock();
                fail_(std::vector<Item>(items.begin() + offset, items.end()));
                return false;
            }
            if (pending_.empty()) deadline_ = Clock::now() + options_.delay;
            const size_t count =
                std::min(entries.size() - offset,
                         options_.max_pending_slices - pending_.size());
            for (size_t i = 0; i < count; ++i) {
                auto& entry = entries[offset++];
                const size_t room = std::numeric_limits<size_t>::max() - bytes_;
                bytes_ += std::min(entry.bytes, room);
                pending_.push_back(std::move(entry));
            }
            lock.unlock();
            ready_.notify_one();
        }
        return true;
    }

    // Stop admission and fail buffered work. Join before the owner stops its
    // delegate: a delivery already running is allowed to finish enqueueing.
    // As with other containers, destruction must not race member calls.
    void stop() {
        std::vector<Entry> rejected;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
            rejected.swap(pending_);
            bytes_ = 0;
        }
        ready_.notify_all();
        space_.notify_all();
        {
            std::lock_guard<std::mutex> lock(join_mutex_);
            if (worker_.joinable()) worker_.join();
        }
        if (!rejected.empty()) {
            std::vector<Item> items;
            items.reserve(rejected.size());
            for (auto& entry : rejected) items.push_back(entry.item);
            fail_(std::move(items));
        }
    }

   private:
    using Clock = std::chrono::steady_clock;
    struct Entry {
        Item item;
        Key key;
        size_t bytes;
    };
    struct Batch {
        std::vector<Item> items;
        size_t bytes = 0;
    };

    void deliver(Batch& batch) {
        if (batch.items.empty()) return;
        bool stopped;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped = stopped_;
        }
        auto items = std::move(batch.items);
        batch = Batch{};
        if (stopped)
            fail_(std::move(items));
        else
            deliver_(std::move(items));
    }

    void flush(std::vector<Entry> entries) {
        std::map<Key, Batch> groups;
        for (auto& entry : entries) {
            auto& batch = groups[entry.key];
            if (!batch.items.empty() &&
                (batch.items.size() == options_.max_slices ||
                 entry.bytes > options_.max_bytes - batch.bytes))
                deliver(batch);
            batch.items.push_back(entry.item);
            if (entry.bytes >= options_.max_bytes)
                deliver(batch);
            else
                batch.bytes += entry.bytes;
        }
        for (auto& [key, batch] : groups) deliver(batch);
    }

    void run() {
        for (;;) {
            std::vector<Entry> entries;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock,
                            [this] { return stopped_ || !pending_.empty(); });
                if (stopped_) return;
                // A full queue must flush too, even when its capacity is below
                // max_slices. New arrivals never extend the first item's timer.
                while (!stopped_ && pending_.size() < options_.max_slices &&
                       pending_.size() < options_.max_pending_slices &&
                       bytes_ < options_.max_bytes &&
                       Clock::now() < deadline_) {
                    ready_.wait_until(lock, deadline_);
                }
                if (stopped_) return;
                entries.swap(pending_);
                bytes_ = 0;
            }
            space_.notify_all();
            flush(std::move(entries));
        }
    }

    const Options options_;
    const KeyFn key_;
    const SizeFn size_;
    const BatchFn deliver_;
    const BatchFn fail_;
    // Protects pending_, bytes_, deadline_, and stopped_.
    std::mutex mutex_;
    std::condition_variable ready_, space_;
    std::vector<Entry> pending_;
    size_t bytes_ = 0;
    Clock::time_point deadline_{};
    bool stopped_ = false;
    std::mutex join_mutex_;
    std::thread worker_;
};

}  // namespace mooncake
#endif  // MOONCAKE_TIMED_SLICE_BATCHER_H
