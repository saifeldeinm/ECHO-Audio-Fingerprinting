#pragma once

#include "DataStructures.h"
#include "Fingerprint.h"
#include "WavIO.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace echo {

    enum class RecognitionStatus {
        Recognized,
        KeepListening,
        NotRecognized
    };

    inline std::string statusToString(RecognitionStatus s) {
        switch (s) {
        case RecognitionStatus::Recognized: return "Recognized";
        case RecognitionStatus::KeepListening: return "Keep Listening";
        default: return "Not Recognized";
        }
    }

    struct TrackInfo {
        uint32_t id = 0;
        std::string title;
        std::string artist;
        std::string filename;
        double durationSec = 0.0;
        uint32_t fingerprintCount = 0;
    };

    struct OffsetBinCount {
        int32_t offset = 0;
        uint32_t votes = 0;
    };

    struct CandidateMetrics {
        uint32_t trackId = 0;
        std::string title;
        std::string artist;
        int32_t dominantOffset = 0;
        double offsetSeconds = 0.0;
        uint32_t dominantVotes = 0;
        uint32_t distinctMatches = 0;
        uint32_t totalTrackVotes = 0;
        double concentration = 0.0;
        double timeCoverage = 0.0;
        double spikeRatio = 0.0;
        double score = 0.0;
        std::vector<OffsetBinCount> offsetDistribution;
    };

    struct DecisionThresholds {
        uint32_t minDominantVotes = 18;
        uint32_t minDistinctMatches = 12;
        double minConcentration = 0.08;
        double minTimeCoverage = 0.12;
        double minMarginRatio = 1.65;
        double minSpikeRatio = 2.40;
        uint32_t keepListeningMinVotes = 6;
    };

    struct RecognitionResult {
        RecognitionStatus status = RecognitionStatus::NotRecognized;
        std::string statusText = "Not Recognized";
        std::string reason;
        double latencyMs = 0.0;
        size_t queryFingerprints = 0;
        size_t queryPeaks = 0;
        double queryDurationSec = 0.0;
        double marginRatio = 0.0;
        std::vector<CandidateMetrics> topCandidates;

        Spectrogram spectrogram;
        std::vector<Peak> peaks;
        std::vector<Fingerprint> fingerprints;
    };

    struct BenchmarkResult {
        double indexLatencyMs = 0.0;
        double linearLatencyMs = 0.0;
        double speedupFactor = 0.0;
        size_t totalStoredPostings = 0;
        size_t queryFingerprints = 0;
        std::string indexMatchedTitle;
        std::string linearMatchedTitle;
    };

    class RecognitionEngine {
    private:
        struct FlatEntry {
            uint32_t key = 0;
            uint32_t trackId = 0;
            uint32_t timeFrame = 0;
        };

        struct HitRecord {
            int32_t offset = 0;
            uint32_t queryFrame = 0;
            uint32_t queryKey = 0;
        };

        InvertedHashIndex index_;
        std::vector<FlatEntry> flatBaseline_;
        std::unordered_map<uint32_t, TrackInfo> tracks_;
        uint32_t nextTrackId_ = 1;
        DecisionThresholds thresholds_;

        static void parseFilenameMeta(const std::string& filepath, std::string& outArtist, std::string& outTitle) {
            std::filesystem::path p(filepath);
            std::string stem = p.stem().string();
            size_t sep = stem.find(" - ");
            if (sep != std::string::npos) {
                outArtist = stem.substr(0, sep);
                outTitle = stem.substr(sep + 3);
            }
            else {
                outArtist = "Unknown Artist";
                outTitle = stem.empty() ? "Untitled Track" : stem;
            }
        }

        static bool writeString(std::ofstream& out, const std::string& s) {
            uint32_t len = static_cast<uint32_t>(s.size());
            out.write(reinterpret_cast<const char*>(&len), sizeof(len));
            if (len > 0) out.write(s.data(), len);
            return out.good();
        }

        static bool readString(std::ifstream& in, std::string& s) {
            uint32_t len = 0;
            if (!in.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
            if (len > 4096) return false;
            s.resize(len);
            if (len > 0 && !in.read(s.data(), len)) return false;
            return true;
        }

        RecognitionResult evaluateFromHits(
            const OffsetHistogram& histogram,
            const std::unordered_map<uint32_t, std::vector<HitRecord>>& trackHits,
            size_t totalQueryFrames,
            size_t queryFpCount,
            size_t queryPeakCount,
            double queryDurationSec,
            bool isLiveMode,
            bool isFinalAttempt) const {

            RecognitionResult res;
            res.queryFingerprints = queryFpCount;
            res.queryPeaks = queryPeakCount;
            res.queryDurationSec = queryDurationSec;

            if (tracks_.empty()) {
                res.status = RecognitionStatus::NotRecognized;
                res.statusText = statusToString(res.status);
                res.reason = "Library is empty. Please index WAV tracks first.";
                return res;
            }

            if (queryFpCount < 10) {
                res.status = (isLiveMode && !isFinalAttempt)
                    ? RecognitionStatus::KeepListening
                    : RecognitionStatus::NotRecognized;
                res.statusText = statusToString(res.status);
                res.reason = (res.status == RecognitionStatus::KeepListening)
                    ? "Collecting more audio signal..."
                    : "Not enough usable spectral peaks (silence or pure noise).";
                return res;
            }

            auto allVotes = histogram.getAllVotes();
            std::unordered_map<uint32_t, std::vector<OffsetBinCount>> trackBins;
            for (const auto& ov : allVotes) {
                trackBins[ov.trackId].push_back({ ov.offsetBin, ov.votes });
            }

            BoundedTopKMinHeap<CandidateMetrics> topHeap(5);

            for (auto& [trackId, bins] : trackBins) {
                auto trackIt = tracks_.find(trackId);
                if (trackIt == tracks_.end()) continue;

                uint32_t totalVotes = 0;
                int32_t bestOffset = 0;
                uint32_t bestClusterVotes = 0;

                for (const auto& b : bins) {
                    totalVotes += b.votes;
                    uint32_t cluster = b.votes
                        + histogram.getVotes(trackId, b.offset - 1)
                        + histogram.getVotes(trackId, b.offset + 1);
                    if (cluster > bestClusterVotes) {
                        bestClusterVotes = cluster;
                        bestOffset = b.offset;
                    }
                }

                // Compute intra-track Spike Ratio: dominant cluster vs background non-adjacent bins
                std::vector<uint32_t> bgClusters;
                for (const auto& b : bins) {
                    if (std::abs(b.offset - bestOffset) > 2) {
                        uint32_t c = b.votes
                            + histogram.getVotes(trackId, b.offset - 1)
                            + histogram.getVotes(trackId, b.offset + 1);
                        bgClusters.push_back(c);
                    }
                }
                double bgNoiseLevel = 2.0;
                if (!bgClusters.empty()) {
                    std::sort(bgClusters.begin(), bgClusters.end(), std::greater<uint32_t>());
                    // Use 3rd-highest non-adjacent bin so repeated choruses still pass while flat noise fails
                    size_t refIdx = std::min<size_t>(2, bgClusters.size() - 1);
                    bgNoiseLevel = std::max(2.0, static_cast<double>(bgClusters[refIdx]));
                }
                double spikeRatio = static_cast<double>(bestClusterVotes) / bgNoiseLevel;

                // Distinct matched fingerprints & time coverage around dominantOffset
                std::unordered_set<uint32_t> distinctKeys;
                uint32_t minFrame = UINT32_MAX;
                uint32_t maxFrame = 0;

                auto hitsIt = trackHits.find(trackId);
                if (hitsIt != trackHits.end()) {
                    for (const auto& h : hitsIt->second) {
                        if (h.offset >= bestOffset - 1 && h.offset <= bestOffset + 1) {
                            distinctKeys.insert(h.queryKey);
                            if (h.queryFrame < minFrame) minFrame = h.queryFrame;
                            if (h.queryFrame > maxFrame) maxFrame = h.queryFrame;
                        }
                    }
                }

                uint32_t distinctMatches = static_cast<uint32_t>(distinctKeys.size());
                double concentration = (totalVotes > 0)
                    ? static_cast<double>(bestClusterVotes) / static_cast<double>(totalVotes)
                    : 0.0;
                if (concentration > 1.0) concentration = 1.0;

                double timeCoverage = 0.0;
                if (totalQueryFrames > 0 && maxFrame >= minFrame && minFrame != UINT32_MAX) {
                    timeCoverage = static_cast<double>(maxFrame - minFrame + 1) / static_cast<double>(totalQueryFrames);
                    if (timeCoverage > 1.0) timeCoverage = 1.0;
                }

                double score = static_cast<double>(distinctMatches)
                    * (0.5 + 0.5 * concentration)
                    * (0.4 + 0.6 * timeCoverage);

                std::sort(bins.begin(), bins.end(), [](const OffsetBinCount& a, const OffsetBinCount& b) {
                    return a.votes > b.votes;
                    });
                if (bins.size() > 12) bins.resize(12);

                CandidateMetrics cand;
                cand.trackId = trackId;
                cand.title = trackIt->second.title;
                cand.artist = trackIt->second.artist;
                cand.dominantOffset = bestOffset;
                cand.offsetSeconds = (static_cast<double>(bestOffset) * HOP_SIZE) / static_cast<double>(TARGET_SAMPLE_RATE);
                cand.dominantVotes = bestClusterVotes;
                cand.distinctMatches = distinctMatches;
                cand.totalTrackVotes = totalVotes;
                cand.concentration = concentration;
                cand.timeCoverage = timeCoverage;
                cand.spikeRatio = spikeRatio;
                cand.score = score;
                cand.offsetDistribution = std::move(bins);

                topHeap.push(cand);
            }

            res.topCandidates = topHeap.extractSortedDescending();

            if (res.topCandidates.empty()) {
                res.status = (isLiveMode && !isFinalAttempt)
                    ? RecognitionStatus::KeepListening
                    : RecognitionStatus::NotRecognized;
                res.statusText = statusToString(res.status);
                res.reason = (res.status == RecognitionStatus::KeepListening)
                    ? "No strong matches yet; keep listening..."
                    : "No matching fingerprints found in the local library.";
                return res;
            }

            const auto& best = res.topCandidates[0];
            double runnerUpScore = (res.topCandidates.size() >= 2) ? res.topCandidates[1].score : 0.0;
            double runnerUpVotes = (res.topCandidates.size() >= 2) ? static_cast<double>(res.topCandidates[1].dominantVotes) : 0.0;
            res.marginRatio = (runnerUpScore > 0.01)
                ? (best.score / runnerUpScore)
                : ((runnerUpVotes > 0.0) ? (best.dominantVotes / runnerUpVotes) : static_cast<double>(best.dominantVotes));

            // Strict Multi-Criteria Acceptance Rules (Eliminates False Accepts)
            bool passVotes = best.dominantVotes >= thresholds_.minDominantVotes;
            bool passDistinct = best.distinctMatches >= thresholds_.minDistinctMatches;
            bool passConc = best.concentration >= thresholds_.minConcentration;
            bool passCoverage = best.timeCoverage >= thresholds_.minTimeCoverage;
            bool passMargin = (res.topCandidates.size() == 1) || (res.marginRatio >= thresholds_.minMarginRatio);
            bool passSpike = best.spikeRatio >= thresholds_.minSpikeRatio;

            bool strongMatch = (best.distinctMatches >= 30 && best.dominantVotes >= 40 && passMargin && passSpike);

            if ((passVotes && passDistinct && passConc && passCoverage && passMargin && passSpike) || strongMatch) {
                res.status = RecognitionStatus::Recognized;
                res.statusText = statusToString(res.status);
                res.reason = "Strong time-aligned evidence across all acceptance criteria (dominant offset spike confirmed).";
            }
            else if (isLiveMode && !isFinalAttempt &&
                (best.dominantVotes >= thresholds_.keepListeningMinVotes || queryDurationSec < 5.0)) {
                res.status = RecognitionStatus::KeepListening;
                res.statusText = statusToString(res.status);
                res.reason = "Partial evidence detected; gathering more audio to confirm.";
            }
            else {
                res.status = RecognitionStatus::NotRecognized;
                res.statusText = statusToString(res.status);
                res.reason = "Evidence below acceptance thresholds (song not in library or insufficient alignment).";
            }

            return res;
        }

    public:
        RecognitionEngine() : index_(8192) {}

        DecisionThresholds& thresholds() { return thresholds_; }
        const DecisionThresholds& thresholds() const { return thresholds_; }

        uint32_t indexSamples(const std::vector<float>& samples,
            const std::string& title,
            const std::string& artist,
            const std::string& filename = "",
            int sampleRate = TARGET_SAMPLE_RATE) {
            if (samples.empty()) return 0;

            auto spec = STFT::compute(samples, sampleRate);
            auto peaks = PeakDetector::detectPeaks(spec);
            auto fps = FingerprintGenerator::generate(peaks);

            uint32_t id = nextTrackId_++;
            for (const auto& fp : fps) {
                index_.insert(fp.key, id, fp.anchorTime);
                flatBaseline_.push_back({ fp.key, id, fp.anchorTime });
            }

            TrackInfo info;
            info.id = id;
            info.title = title;
            info.artist = artist;
            info.filename = filename;
            info.durationSec = static_cast<double>(samples.size()) / static_cast<double>(sampleRate);
            info.fingerprintCount = static_cast<uint32_t>(fps.size());
            tracks_[id] = info;

            return id;
        }

        uint32_t indexWavFile(const std::string& filepath,
            const std::string& customTitle = "",
            const std::string& customArtist = "") {
            AudioBuffer buf = WavIO::loadWav(filepath);
            if (!buf.ok) return 0;

            std::string artist, title;
            parseFilenameMeta(filepath, artist, title);
            if (!customTitle.empty()) title = customTitle;
            if (!customArtist.empty()) artist = customArtist;

            std::string fname = std::filesystem::path(filepath).filename().string();
            return indexSamples(buf.samples, title, artist, fname, buf.sampleRate);
        }

        size_t indexDirectory(const std::string& folderPath) {
            if (!std::filesystem::exists(folderPath) || !std::filesystem::is_directory(folderPath)) {
                return 0;
            }
            size_t count = 0;
            for (const auto& entry : std::filesystem::directory_iterator(folderPath)) {
                if (!entry.is_regular_file()) continue;
                auto ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                    });
                if (ext == ".wav") {
                    if (indexWavFile(entry.path().string()) != 0) {
                        ++count;
                    }
                }
            }
            return count;
        }

        bool updateTrackMetadata(uint32_t trackId, const std::string& newTitle, const std::string& newArtist) {
            auto it = tracks_.find(trackId);
            if (it == tracks_.end()) return false;
            if (!newTitle.empty()) it->second.title = newTitle;
            if (!newArtist.empty()) it->second.artist = newArtist;
            return true;
        }

        bool deleteTrack(uint32_t trackId) {
            auto it = tracks_.find(trackId);
            if (it == tracks_.end()) return false;

            tracks_.erase(it);
            index_.removeTrack(trackId);
            flatBaseline_.erase(
                std::remove_if(flatBaseline_.begin(), flatBaseline_.end(),
                    [trackId](const FlatEntry& e) { return e.trackId == trackId; }),
                flatBaseline_.end());
            return true;
        }

        std::vector<TrackInfo> listTracks() const {
            std::vector<TrackInfo> list;
            list.reserve(tracks_.size());
            for (const auto& [id, info] : tracks_) {
                list.push_back(info);
            }
            std::sort(list.begin(), list.end(), [](const TrackInfo& a, const TrackInfo& b) {
                return a.id < b.id;
                });
            return list;
        }

        size_t trackCount() const { return tracks_.size(); }
        size_t uniqueFingerprintKeys() const { return index_.uniqueKeys(); }
        size_t totalStoredPostings() const { return index_.totalPostings(); }
        double indexLoadFactor() const { return index_.loadFactor(); }

        // Exact 32-bit key lookup in O(1) average time (eliminates 3x false-collision noise)
        RecognitionResult recognizeSamples(const std::vector<float>& samples,
            bool isLiveMode = false,
            bool isFinalAttempt = true,
            bool includeVisuals = false) const {
            auto t0 = std::chrono::high_resolution_clock::now();

            auto spec = STFT::compute(samples, TARGET_SAMPLE_RATE);
            auto peaks = PeakDetector::detectPeaks(spec);
            auto queryFps = FingerprintGenerator::generate(peaks);

            OffsetHistogram histogram(2048);
            std::unordered_map<uint32_t, std::vector<HitRecord>> trackHits;

            for (const auto& qfp : queryFps) {
                const PostingList* pl = index_.find(qfp.key);
                if (!pl) continue;
                for (const auto& post : pl->items) {
                    int32_t offset = static_cast<int32_t>(post.timeFrame) - static_cast<int32_t>(qfp.anchorTime);
                    histogram.addVote(post.trackId, offset, 1);
                    trackHits[post.trackId].push_back({ offset, qfp.anchorTime, qfp.key });
                }
            }

            double durSec = static_cast<double>(samples.size()) / static_cast<double>(TARGET_SAMPLE_RATE);
            RecognitionResult res = evaluateFromHits(
                histogram, trackHits, spec.numFrames, queryFps.size(), peaks.size(),
                durSec, isLiveMode, isFinalAttempt);

            auto t1 = std::chrono::high_resolution_clock::now();
            res.latencyMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

            if (includeVisuals) {
                res.spectrogram = std::move(spec);
                res.peaks = std::move(peaks);
                res.fingerprints = std::move(queryFps);
            }
            return res;
        }

        RecognitionResult recognizeWavFile(const std::string& filepath, bool includeVisuals = false) const {
            AudioBuffer buf = WavIO::loadWav(filepath);
            if (!buf.ok) {
                RecognitionResult err;
                err.status = RecognitionStatus::NotRecognized;
                err.statusText = "Not Recognized";
                err.reason = buf.errorMessage;
                return err;
            }
            return recognizeSamples(buf.samples, false, true, includeVisuals);
        }

        BenchmarkResult benchmarkIndexVsLinearScan(const std::vector<float>& querySamples) const {
            BenchmarkResult bench;
            auto spec = STFT::compute(querySamples, TARGET_SAMPLE_RATE);
            auto peaks = PeakDetector::detectPeaks(spec);
            auto queryFps = FingerprintGenerator::generate(peaks);

            bench.totalStoredPostings = flatBaseline_.size();
            bench.queryFingerprints = queryFps.size();
            double durSec = static_cast<double>(querySamples.size()) / static_cast<double>(TARGET_SAMPLE_RATE);

            // 1. Inverted Hash Index O(Q)
            auto t0 = std::chrono::high_resolution_clock::now();
            OffsetHistogram histIdx(2048);
            std::unordered_map<uint32_t, std::vector<HitRecord>> hitsIdx;
            for (const auto& qfp : queryFps) {
                const PostingList* pl = index_.find(qfp.key);
                if (!pl) continue;
                for (const auto& post : pl->items) {
                    int32_t offset = static_cast<int32_t>(post.timeFrame) - static_cast<int32_t>(qfp.anchorTime);
                    histIdx.addVote(post.trackId, offset, 1);
                    hitsIdx[post.trackId].push_back({ offset, qfp.anchorTime, qfp.key });
                }
            }
            auto resIdx = evaluateFromHits(histIdx, hitsIdx, spec.numFrames, queryFps.size(), peaks.size(), durSec, false, true);
            auto t1 = std::chrono::high_resolution_clock::now();
            bench.indexLatencyMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            bench.indexMatchedTitle = (resIdx.status == RecognitionStatus::Recognized && !resIdx.topCandidates.empty())
                ? resIdx.topCandidates[0].title
                : "Not Recognized";

            // 2. Linear Scan Baseline O(N)
            auto t2 = std::chrono::high_resolution_clock::now();
            std::unordered_map<uint32_t, std::vector<uint32_t>> queryKeyTimes;
            queryKeyTimes.reserve(queryFps.size() * 2 + 1);
            for (const auto& qfp : queryFps) {
                queryKeyTimes[qfp.key].push_back(qfp.anchorTime);
            }

            OffsetHistogram histLin(2048);
            std::unordered_map<uint32_t, std::vector<HitRecord>> hitsLin;
            for (const auto& entry : flatBaseline_) {
                auto it = queryKeyTimes.find(entry.key);
                if (it == queryKeyTimes.end()) continue;
                for (uint32_t qTime : it->second) {
                    int32_t offset = static_cast<int32_t>(entry.timeFrame) - static_cast<int32_t>(qTime);
                    histLin.addVote(entry.trackId, offset, 1);
                    hitsLin[entry.trackId].push_back({ offset, qTime, entry.key });
                }
            }
            auto resLin = evaluateFromHits(histLin, hitsLin, spec.numFrames, queryFps.size(), peaks.size(), durSec, false, true);
            auto t3 = std::chrono::high_resolution_clock::now();
            bench.linearLatencyMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
            bench.linearMatchedTitle = (resLin.status == RecognitionStatus::Recognized && !resLin.topCandidates.empty())
                ? resLin.topCandidates[0].title
                : "Not Recognized";

            bench.speedupFactor = (bench.indexLatencyMs > 1e-6)
                ? (bench.linearLatencyMs / bench.indexLatencyMs)
                : 1.0;
            return bench;
        }

        bool saveLibrary(const std::string& dbPath) const {
            std::ofstream out(dbPath, std::ios::binary);
            if (!out.is_open()) return false;

            const char magic[4] = { 'E', 'C', 'H', 'O' };
            uint32_t version = 1;
            out.write(magic, 4);
            out.write(reinterpret_cast<const char*>(&version), sizeof(version));
            out.write(reinterpret_cast<const char*>(&nextTrackId_), sizeof(nextTrackId_));

            uint32_t numTracks = static_cast<uint32_t>(tracks_.size());
            out.write(reinterpret_cast<const char*>(&numTracks), sizeof(numTracks));
            for (const auto& [id, t] : tracks_) {
                out.write(reinterpret_cast<const char*>(&t.id), sizeof(t.id));
                out.write(reinterpret_cast<const char*>(&t.durationSec), sizeof(t.durationSec));
                out.write(reinterpret_cast<const char*>(&t.fingerprintCount), sizeof(t.fingerprintCount));
                if (!writeString(out, t.title) || !writeString(out, t.artist) || !writeString(out, t.filename)) {
                    return false;
                }
            }

            uint32_t numKeys = static_cast<uint32_t>(index_.uniqueKeys());
            out.write(reinterpret_cast<const char*>(&numKeys), sizeof(numKeys));
            index_.forEachEntry([&](uint32_t key, const PostingList& pl) {
                out.write(reinterpret_cast<const char*>(&key), sizeof(key));
                uint32_t pCount = static_cast<uint32_t>(pl.items.size());
                out.write(reinterpret_cast<const char*>(&pCount), sizeof(pCount));
                for (const auto& p : pl.items) {
                    out.write(reinterpret_cast<const char*>(&p.trackId), sizeof(p.trackId));
                    out.write(reinterpret_cast<const char*>(&p.timeFrame), sizeof(p.timeFrame));
                }
                });

            return out.good();
        }

        bool loadLibrary(const std::string& dbPath) {
            std::ifstream in(dbPath, std::ios::binary);
            if (!in.is_open()) return false;

            char magic[4] = {};
            uint32_t version = 0;
            uint32_t savedNextId = 1;
            if (!in.read(magic, 4) || std::memcmp(magic, "ECHO", 4) != 0) return false;
            if (!in.read(reinterpret_cast<char*>(&version), sizeof(version)) || version != 1) return false;
            if (!in.read(reinterpret_cast<char*>(&savedNextId), sizeof(savedNextId))) return false;

            uint32_t numTracks = 0;
            if (!in.read(reinterpret_cast<char*>(&numTracks), sizeof(numTracks)) || numTracks > 100000) return false;

            std::unordered_map<uint32_t, TrackInfo> loadedTracks;
            for (uint32_t i = 0; i < numTracks; ++i) {
                TrackInfo t;
                if (!in.read(reinterpret_cast<char*>(&t.id), sizeof(t.id))) return false;
                if (!in.read(reinterpret_cast<char*>(&t.durationSec), sizeof(t.durationSec))) return false;
                if (!in.read(reinterpret_cast<char*>(&t.fingerprintCount), sizeof(t.fingerprintCount))) return false;
                if (!readString(in, t.title) || !readString(in, t.artist) || !readString(in, t.filename)) return false;
                loadedTracks[t.id] = std::move(t);
            }

            uint32_t numKeys = 0;
            if (!in.read(reinterpret_cast<char*>(&numKeys), sizeof(numKeys))) return false;

            index_.clear();
            flatBaseline_.clear();
            tracks_ = std::move(loadedTracks);
            nextTrackId_ = savedNextId;

            for (uint32_t k = 0; k < numKeys; ++k) {
                uint32_t key = 0;
                uint32_t pCount = 0;
                if (!in.read(reinterpret_cast<char*>(&key), sizeof(key))) return false;
                if (!in.read(reinterpret_cast<char*>(&pCount), sizeof(pCount))) return false;
                for (uint32_t p = 0; p < pCount; ++p) {
                    uint32_t tid = 0, tf = 0;
                    if (!in.read(reinterpret_cast<char*>(&tid), sizeof(tid))) return false;
                    if (!in.read(reinterpret_cast<char*>(&tf), sizeof(tf))) return false;
                    index_.insert(key, tid, tf);
                    flatBaseline_.push_back({ key, tid, tf });
                }
            }

            return true;
        }
    };

} // namespace echo