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

#include "transport/ascend_transport/ascend_direct_transport/timed_slice_batcher.h"

#include <gtest/gtest.h>
#include <future>
#include <numeric>
#include <tuple>

namespace mooncake {
namespace {
using namespace std::chrono_literals;
using Route = std::tuple<int, int, int>;
struct Item {
    size_t id;
    Route route;
    size_t bytes;
};
using Queue = TimedSliceBatcher<Item, Route>;

struct Results {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::vector<Item>> batches;
    std::vector<Item> failed;
    size_t count = 0;

    void deliver(std::vector<Item> items) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            count += items.size();
            batches.push_back(std::move(items));
        }
        cv.notify_all();
    }
    void fail(std::vector<Item> items) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            count += items.size();
            failed.insert(failed.end(), items.begin(), items.end());
        }
        cv.notify_all();
    }
    bool wait(size_t n) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, 3s, [&] { return count >= n; });
    }
};
auto key = [](Item item) { return item.route; };
auto bytes = [](Item item) { return item.bytes; };

TEST(TimedSliceBatcherTest,
     CrossSubmissionBatchingKeepsEngineTargetAndOpcodeSeparate) {
    Results result;
    Queue::Options options;
    options.max_slices = 8;
    options.delay = 5s;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    const std::vector<Route> routes{{0, 1, 0}, {1, 1, 0}, {0, 2, 0}, {0, 1, 1}};
    for (size_t i = 0; i < 8; ++i) {
        ASSERT_TRUE(queue.enqueue({{i, routes[i % 4], 1}}));
    }
    EXPECT_TRUE(result.wait(8));
    queue.stop();
    ASSERT_TRUE(result.failed.empty());
    ASSERT_EQ(result.batches.size(), 4);
    for (const auto& batch : result.batches) {
        ASSERT_EQ(batch.size(), 2);
        EXPECT_EQ(batch[0].route, batch[1].route);
        EXPECT_EQ(batch[0].id + 4, batch[1].id);
    }
}

TEST(TimedSliceBatcherTest, FlushesPartialBatchAtDeadline) {
    Results result;
    Queue::Options options;
    options.delay = 1000us;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    queue.enqueue({{0, {0, 0, 0}, 1}});
    EXPECT_TRUE(result.wait(1));
    queue.stop();
    EXPECT_TRUE(result.failed.empty());
}

TEST(TimedSliceBatcherTest, EnforcesByteBudgetAndDeliversOversizedItemAlone) {
    Results result;
    Queue::Options options;
    options.max_bytes = 10;
    options.delay = 1000us;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    queue.enqueue(
        {{0, {}, 6}, {1, {}, 4}, {2, {}, 20}, {3, {}, 7}, {4, {}, 4}});
    EXPECT_TRUE(result.wait(5));
    queue.stop();
    EXPECT_TRUE(result.failed.empty());
    std::vector<size_t> ids;
    for (const auto& batch : result.batches) {
        size_t total = 0;
        for (auto item : batch) {
            total += item.bytes;
            ids.push_back(item.id);
        }
        EXPECT_TRUE(total <= 10 || (batch.size() == 1 && batch[0].bytes == 20));
    }
    EXPECT_EQ(ids, (std::vector<size_t>{0, 1, 2, 3, 4}));
}

TEST(TimedSliceBatcherTest,
     CapacityBelowBatchSizeFlushesWithoutWaitingForTimer) {
    Results result;
    Queue::Options options;
    options.max_pending_slices = 2;
    options.delay = 5s;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    auto producer = std::async(std::launch::async, [&] {
        return queue.enqueue({{0, {}, 1},
                              {1, {}, 1},
                              {2, {}, 1},
                              {3, {}, 1},
                              {4, {}, 1},
                              {5, {}, 1}});
    });
    EXPECT_TRUE(result.wait(6));
    queue.stop();
    EXPECT_TRUE(producer.get());
    EXPECT_TRUE(result.failed.empty());
}

TEST(TimedSliceBatcherTest,
     StopFailsBufferedItemsAndRejectsNewWorkExactlyOnce) {
    Results result;
    Queue::Options options;
    options.delay = 5s;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    EXPECT_TRUE(queue.enqueue({{0, {}, 1}, {1, {}, 1}}));
    queue.stop();
    EXPECT_FALSE(queue.enqueue({{2, {}, 1}}));
    queue.stop();
    EXPECT_TRUE(result.batches.empty());
    ASSERT_EQ(result.failed.size(), 3);
    for (size_t i = 0; i < 3; ++i) EXPECT_EQ(result.failed[i].id, i);
}

TEST(TimedSliceBatcherTest, StopUnblocksAdmissionAndWaitsForDelivery) {
    Results result;
    Queue::Options options;
    options.max_slices = 1;
    options.max_pending_slices = 1;
    std::promise<void> entered, release;
    auto entered_future = entered.get_future();
    auto release_future = release.get_future().share();
    Queue queue(
        options, key, bytes,
        [&](auto items) {
            entered.set_value();
            release_future.wait();
            result.deliver(std::move(items));
        },
        [&](auto items) { result.fail(std::move(items)); });
    queue.enqueue({{0, {}, 1}});
    ASSERT_EQ(entered_future.wait_for(3s), std::future_status::ready);
    std::promise<void> producer_entered;
    auto producer_signal = producer_entered.get_future();
    auto producer = std::async(std::launch::async, [&] {
        producer_entered.set_value();
        return queue.enqueue({{1, {}, 1}, {2, {}, 1}, {3, {}, 1}});
    });
    producer_signal.wait();
    auto stopping = std::async(std::launch::async, [&] { queue.stop(); });
    EXPECT_EQ(producer.wait_for(3s), std::future_status::ready);
    EXPECT_EQ(stopping.wait_for(0s), std::future_status::timeout);
    release.set_value();
    stopping.get();
    EXPECT_FALSE(producer.get());
    EXPECT_EQ(result.count, 4);
    EXPECT_EQ(result.failed.size(), 3);
    ASSERT_EQ(result.batches.size(), 1);
    EXPECT_EQ(result.batches[0][0].id, 0);
}

TEST(TimedSliceBatcherTest,
     ConcurrentProducersPreserveItemsAndPerProducerOrder) {
    Results result;
    Queue::Options options;
    options.max_slices = 7;
    options.max_pending_slices = 13;
    options.delay = 1000us;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    constexpr size_t producers = 8, per_producer = 200;
    std::vector<std::thread> threads;
    for (size_t p = 0; p < producers; ++p) {
        threads.emplace_back([&, p] {
            for (size_t i = 0; i < per_producer; i += 4) {
                std::vector<Item> items;
                for (size_t j = i; j < i + 4; ++j)
                    items.push_back({p * per_producer + j, {0, 0, 0}, 1});
                EXPECT_TRUE(queue.enqueue(std::move(items)));
            }
        });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_TRUE(result.wait(producers * per_producer));
    queue.stop();
    EXPECT_TRUE(result.failed.empty());
    std::vector<size_t> seen(producers * per_producer, 0), next(producers, 0);
    for (const auto& batch : result.batches) {
        EXPECT_LE(batch.size(), options.max_slices);
        for (auto item : batch) {
            ASSERT_LT(item.id, seen.size());
            ++seen[item.id];
            const auto p = item.id / per_producer;
            EXPECT_EQ(item.id % per_producer, next[p]++);
        }
    }
    for (auto count : seen) EXPECT_EQ(count, 1);
}

TEST(TimedSliceBatcherTest, SaturatingByteCountStillTriggersFlush) {
    Results result;
    Queue::Options options;
    options.max_bytes = std::numeric_limits<size_t>::max();
    options.delay = 5s;
    Queue queue(
        options, key, bytes,
        [&](auto items) { result.deliver(std::move(items)); },
        [&](auto items) { result.fail(std::move(items)); });
    queue.enqueue({{0, {}, options.max_bytes - 1}, {1, {}, 4}});
    EXPECT_TRUE(result.wait(2));
    queue.stop();
    EXPECT_TRUE(result.failed.empty());
    EXPECT_EQ(result.batches.size(), 2);
}
}  // namespace
}  // namespace mooncake
