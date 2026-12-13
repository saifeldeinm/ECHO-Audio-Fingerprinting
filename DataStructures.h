#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

namespace echo {

    // ============================================================================
    // Helper Struct: Posting & PostingList
    // Stores every occurrence (trackId, timeFrame) of a single 32-bit fingerprint.
    // Append: O(1) amortized | Read: O(L) where L <= MAX_POSTINGS
    // ============================================================================
    struct Posting {
        uint32_t trackId = 0;
        uint32_t timeFrame = 0;
    };

    struct PostingList {
        // Cap overly common fingerprints so they never slow down queries
        static constexpr size_t MAX_POSTINGS = 512;
        std::vector<Posting> items;

        bool add(uint32_t trackId, uint32_t timeFrame) {
            if (items.size() >= MAX_POSTINGS) return false;
            items.push_back({ trackId, timeFrame });
            return true;
        }
    };

    // ============================================================================
    // Custom Data Structure #2: Inverted Hash Index (Open Addressing, Linear Probing)
    // Maps: 32-bit fingerprint key -> PostingList
    // Average Lookup & Insert: O(1) | Space: O(K + P) (keys + total postings)
    // ============================================================================
    class InvertedHashIndex {
    private:
        enum SlotState : uint8_t { EMPTY = 0, OCCUPIED = 1, DELETED = 2 };

        struct Slot {
            uint32_t key = 0;
            PostingList postings;
            SlotState state = EMPTY;
        };

        std::vector<Slot> table_;
        size_t keyCount_ = 0;
        size_t totalPostings_ = 0;

        // MurmurHash3 32-bit integer mixer for uniform bucket distribution
        static uint32_t hashKey(uint32_t x) {
            x ^= x >> 16;
            x *= 0x85ebca6bu;
            x ^= x >> 13;
            x *= 0xc2b2ae35u;
            x ^= x >> 16;
            return x;
        }

        static size_t nextPowerOfTwo(size_t n) {
            size_t p = 16;
            while (p < n) p <<= 1;
            return p;
        }

        void rehash(size_t newCapacity) {
            std::vector<Slot> oldTable = std::move(table_);
            table_.assign(newCapacity, Slot{});
            size_t mask = newCapacity - 1;

            for (auto& slot : oldTable) {
                if (slot.state == OCCUPIED) {
                    size_t idx = hashKey(slot.key) & mask;
                    while (table_[idx].state == OCCUPIED) {
                        idx = (idx + 1) & mask;
                    }
                    table_[idx].key = slot.key;
                    table_[idx].postings = std::move(slot.postings);
                    table_[idx].state = OCCUPIED;
                }
            }
        }

    public:
        explicit InvertedHashIndex(size_t initialCapacity = 4096) {
            table_.assign(nextPowerOfTwo(initialCapacity), Slot{});
        }

        void clear() {
            for (auto& s : table_) {
                s.state = EMPTY;
                s.postings.items.clear();
            }
            keyCount_ = 0;
            totalPostings_ = 0;
        }

        // Average O(1) insert; triggers O(N) rehash when load factor > 0.70
        void insert(uint32_t key, uint32_t trackId, uint32_t timeFrame) {
            if ((keyCount_ + 1) * 10 >= table_.size() * 7) {
                rehash(table_.size() * 2);
            }

            size_t mask = table_.size() - 1;
            size_t idx = hashKey(key) & mask;
            size_t firstDeleted = SIZE_MAX;

            while (true) {
                if (table_[idx].state == EMPTY) {
                    size_t target = (firstDeleted != SIZE_MAX) ? firstDeleted : idx;
                    table_[target].key = key;
                    table_[target].postings.items.clear();
                    if (table_[target].postings.add(trackId, timeFrame)) {
                        ++totalPostings_;
                    }
                    table_[target].state = OCCUPIED;
                    ++keyCount_;
                    return;
                }
                if (table_[idx].state == OCCUPIED && table_[idx].key == key) {
                    if (table_[idx].postings.add(trackId, timeFrame)) {
                        ++totalPostings_;
                    }
                    return;
                }
                if (table_[idx].state == DELETED && firstDeleted == SIZE_MAX) {
                    firstDeleted = idx;
                }
                idx = (idx + 1) & mask;
            }
        }

        // Average O(1) lookup; returns nullptr if fingerprint does not exist
        const PostingList* find(uint32_t key) const {
            if (keyCount_ == 0) return nullptr;
            size_t mask = table_.size() - 1;
            size_t idx = hashKey(key) & mask;

            for (size_t probes = 0; probes < table_.size(); ++probes) {
                if (table_[idx].state == EMPTY) return nullptr;
                if (table_[idx].state == OCCUPIED && table_[idx].key == key) {
                    return &table_[idx].postings;
                }
                idx = (idx + 1) & mask;
            }
            return nullptr;
        }

        // Deletes all postings belonging to a removed track (supports CRUD Delete)
        size_t removeTrack(uint32_t trackId) {
            size_t removed = 0;
            for (auto& slot : table_) {
                if (slot.state != OCCUPIED) continue;
                auto& vec = slot.postings.items;
                size_t before = vec.size();
                vec.erase(std::remove_if(vec.begin(), vec.end(),
                    [trackId](const Posting& p) { return p.trackId == trackId; }),
                    vec.end());
                size_t diff = before - vec.size();
                removed += diff;
                totalPostings_ -= diff;

                if (vec.empty()) {
                    slot.state = DELETED;
                    --keyCount_;
                }
            }
            return removed;
        }

        // Iterates all stored (key, PostingList) pairs (used for saving DB & stats)
        template <typename Fn>
        void forEachEntry(Fn&& fn) const {
            for (const auto& slot : table_) {
                if (slot.state == OCCUPIED) {
                    fn(slot.key, slot.postings);
                }
            }
        }

        size_t uniqueKeys() const { return keyCount_; }
        size_t totalPostings() const { return totalPostings_; }
        size_t capacity() const { return table_.size(); }
        double loadFactor() const {
            return table_.empty() ? 0.0 : static_cast<double>(keyCount_) / static_cast<double>(table_.size());
        }
    };

    // ============================================================================
    // Custom Data Structure #3: Offset Histogram (Hash Map: (trackId, offset) -> votes)
    // Counts time-alignment votes for every candidate track.
    // Average Update: O(1) | Pass over active bins: O(U)
    // ============================================================================
    struct OffsetVote {
        uint32_t trackId = 0;
        int32_t offsetBin = 0;
        uint32_t votes = 0;
    };

    class OffsetHistogram {
    private:
        struct Entry {
            uint64_t packedKey = 0;
            uint32_t votes = 0;
            bool occupied = false;
        };

        std::vector<Entry> table_;
        std::vector<size_t> usedSlots_;
        size_t count_ = 0;

        static uint64_t pack(uint32_t trackId, int32_t offsetBin) {
            return (static_cast<uint64_t>(trackId) << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(offsetBin));
        }

        static uint32_t unpackTrack(uint64_t packed) {
            return static_cast<uint32_t>(packed >> 32);
        }

        static int32_t unpackOffset(uint64_t packed) {
            return static_cast<int32_t>(static_cast<uint32_t>(packed & 0xFFFFFFFFULL));
        }

        static uint64_t hash64(uint64_t x) {
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            return x;
        }

        void rehash(size_t newCapacity) {
            std::vector<Entry> oldTable = std::move(table_);
            table_.assign(newCapacity, Entry{});
            usedSlots_.clear();
            size_t mask = newCapacity - 1;

            for (const auto& e : oldTable) {
                if (e.occupied) {
                    size_t idx = static_cast<size_t>(hash64(e.packedKey)) & mask;
                    while (table_[idx].occupied) {
                        idx = (idx + 1) & mask;
                    }
                    table_[idx] = e;
                    usedSlots_.push_back(idx);
                }
            }
        }

    public:
        explicit OffsetHistogram(size_t initialCapacity = 2048) {
            size_t cap = 16;
            while (cap < initialCapacity) cap <<= 1;
            table_.assign(cap, Entry{});
        }

        void clear() {
            for (size_t idx : usedSlots_) {
                table_[idx].occupied = false;
                table_[idx].votes = 0;
            }
            usedSlots_.clear();
            count_ = 0;
        }

        // O(1) average vote increment
        void addVote(uint32_t trackId, int32_t offsetBin, uint32_t weight = 1) {
            if ((count_ + 1) * 10 >= table_.size() * 7) {
                rehash(table_.size() * 2);
            }

            uint64_t key = pack(trackId, offsetBin);
            size_t mask = table_.size() - 1;
            size_t idx = static_cast<size_t>(hash64(key)) & mask;

            while (table_[idx].occupied) {
                if (table_[idx].packedKey == key) {
                    table_[idx].votes += weight;
                    return;
                }
                idx = (idx + 1) & mask;
            }

            table_[idx].packedKey = key;
            table_[idx].votes = weight;
            table_[idx].occupied = true;
            usedSlots_.push_back(idx);
            ++count_;
        }

        // O(1) average lookup
        uint32_t getVotes(uint32_t trackId, int32_t offsetBin) const {
            if (count_ == 0) return 0;
            uint64_t key = pack(trackId, offsetBin);
            size_t mask = table_.size() - 1;
            size_t idx = static_cast<size_t>(hash64(key)) & mask;

            while (table_[idx].occupied) {
                if (table_[idx].packedKey == key) return table_[idx].votes;
                idx = (idx + 1) & mask;
            }
            return 0;
        }

        // O(U) extraction of all active (track, offset, votes) bins
        std::vector<OffsetVote> getAllVotes() const {
            std::vector<OffsetVote> out;
            out.reserve(usedSlots_.size());
            for (size_t idx : usedSlots_) {
                const auto& e = table_[idx];
                out.push_back({ unpackTrack(e.packedKey), unpackOffset(e.packedKey), e.votes });
            }
            return out;
        }

        size_t uniqueBins() const { return count_; }
    };

    // ============================================================================
    // Custom Data Structure #4: Bounded Top-K Min-Heap
    // Keeps only the K highest-scoring candidates. Root is the weakest kept item.
    // Time Complexity: O(M log K) for M candidates | Space Complexity: O(K)
    // ============================================================================
    template <typename T>
    class BoundedTopKMinHeap {
    private:
        size_t maxK_ = 5;
        std::vector<T> heap_;

        void siftUp(size_t idx) {
            while (idx > 0) {
                size_t parent = (idx - 1) / 2;
                if (heap_[idx].score < heap_[parent].score) {
                    std::swap(heap_[idx], heap_[parent]);
                    idx = parent;
                }
                else {
                    break;
                }
            }
        }

        void siftDown(size_t idx) {
            size_t n = heap_.size();
            while (true) {
                size_t left = 2 * idx + 1;
                size_t right = 2 * idx + 2;
                size_t smallest = idx;

                if (left < n && heap_[left].score < heap_[smallest].score) smallest = left;
                if (right < n && heap_[right].score < heap_[smallest].score) smallest = right;

                if (smallest != idx) {
                    std::swap(heap_[idx], heap_[smallest]);
                    idx = smallest;
                }
                else {
                    break;
                }
            }
        }

    public:
        explicit BoundedTopKMinHeap(size_t k = 5) : maxK_(k > 0 ? k : 1) {
            heap_.reserve(maxK_);
        }

        void clear() { heap_.clear(); }
        bool empty() const { return heap_.empty(); }
        size_t size() const { return heap_.size(); }

        // O(log K) insertion; replaces root if new candidate beats the weakest kept
        void push(const T& item) {
            if (heap_.size() < maxK_) {
                heap_.push_back(item);
                siftUp(heap_.size() - 1);
            }
            else if (item.score > heap_[0].score) {
                heap_[0] = item;
                siftDown(0);
            }
        }

        // Extracts all kept candidates sorted from highest score to lowest: O(K log K)
        std::vector<T> extractSortedDescending() {
            std::vector<T> result;
            result.reserve(heap_.size());
            while (!heap_.empty()) {
                result.push_back(heap_[0]);
                heap_[0] = heap_.back();
                heap_.pop_back();
                if (!heap_.empty()) siftDown(0);
            }
            std::reverse(result.begin(), result.end());
            return result;
        }
    };

    // ============================================================================
    // Custom Data Structure #5: Lock-Free SPSC Ring Buffer
    // Single-Producer Single-Consumer circular buffer with preallocated memory.
    // Push & Pop: O(1), zero locks, zero heap allocation after construction.
    // ============================================================================
    template <typename T>
    class SPSCRingBuffer {
    private:
        std::vector<T> buffer_;
        size_t mask_ = 0;
        std::atomic<size_t> head_{ 0 }; // Consumer read cursor
        std::atomic<size_t> tail_{ 0 }; // Producer write cursor
        std::atomic<uint64_t> overrunCount_{ 0 };

        static size_t nextPowerOfTwo(size_t n) {
            size_t p = 2;
            while (p < n) p <<= 1;
            return p;
        }

    public:
        explicit SPSCRingBuffer(size_t capacity = 65536) {
            size_t cap = nextPowerOfTwo(capacity);
            buffer_.resize(cap);
            mask_ = cap - 1;
        }

        // Producer-only O(1) push; returns false and counts overrun if full
        bool push(const T& item) {
            size_t t = tail_.load(std::memory_order_relaxed);
            size_t nextT = (t + 1) & mask_;
            if (nextT == head_.load(std::memory_order_acquire)) {
                overrunCount_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            buffer_[t] = item;
            tail_.store(nextT, std::memory_order_release);
            return true;
        }

        // Consumer-only O(1) pop; returns false if empty
        bool pop(T& out) {
            size_t h = head_.load(std::memory_order_relaxed);
            if (h == tail_.load(std::memory_order_acquire)) {
                return false;
            }
            out = buffer_[h];
            head_.store((h + 1) & mask_, std::memory_order_release);
            return true;
        }

        size_t pushBatch(const T* data, size_t count) {
            size_t written = 0;
            for (size_t i = 0; i < count; ++i) {
                if (push(data[i])) ++written;
            }
            return written;
        }

        size_t popBatch(std::vector<T>& out, size_t maxCount) {
            size_t read = 0;
            T val{};
            while (read < maxCount && pop(val)) {
                out.push_back(val);
                ++read;
            }
            return read;
        }

        void clear() {
            head_.store(0, std::memory_order_relaxed);
            tail_.store(0, std::memory_order_relaxed);
        }

        size_t capacity() const { return buffer_.size() - 1; }
        uint64_t overruns() const { return overrunCount_.load(std::memory_order_relaxed); }

        size_t available() const {
            size_t t = tail_.load(std::memory_order_acquire);
            size_t h = head_.load(std::memory_order_acquire);
            return (t - h) & mask_;
        }
    };

} // namespace echo