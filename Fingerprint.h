#pragma once

#include "DSP.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace echo {

    // ============================================================================
    // Custom Data Structure #1: Monotonic Deque (Sliding-Window Maximum)
    // Time Complexity: O(N) total across an array of length N (amortized O(1)/step)
    // Space Complexity: O(W) where W is the window size
    // ============================================================================
    class MonotonicDeque {
    private:
        std::vector<int> indices_;
        std::vector<float> values_;
        size_t head_ = 0;
        size_t tail_ = 0;
        size_t capacity_ = 0;

    public:
        explicit MonotonicDeque(size_t maxElements)
            : indices_(maxElements + 1), values_(maxElements + 1), capacity_(maxElements + 1) {
        }

        void clear() {
            head_ = 0;
            tail_ = 0;
        }

        bool empty() const { return head_ == tail_; }

        void push(int idx, float val) {
            while (!empty() && values_[tail_ - 1] <= val) {
                --tail_;
            }
            indices_[tail_] = idx;
            values_[tail_] = val;
            ++tail_;
        }

        void popExpired(int minValidIdx) {
            while (!empty() && indices_[head_] < minValidIdx) {
                ++head_;
            }
        }

        float maxVal() const {
            return empty() ? 0.0f : values_[head_];
        }
    };

    struct Peak {
        uint32_t timeFrame = 0;
        uint16_t freqBin = 0;
        float magnitude = 0.0f;
    };

    struct Fingerprint {
        uint32_t key = 0;          // Packed [f1 (10 bits) | f2 (10 bits) | dt (12 bits)]
        uint32_t anchorTime = 0;
        uint16_t f1 = 0;
        uint16_t f2 = 0;
        uint16_t dt = 0;
    };

    class PeakDetector {
    public:
        static constexpr int FREQ_RADIUS = 8;              // +/- 8 bins (~86 Hz)
        static constexpr int TIME_RADIUS = 3;              // +/- 3 frames (~139 ms)
        static constexpr float NOISE_FLOOR = 1.20f;        // Rejects silence / ambient mic hum
        static constexpr float RELATIVE_THRESHOLD = 1.75f; // Volume-invariant multiplier
        static constexpr size_t MAX_PEAKS_PER_FRAME = 4;   // Keep only crispest spectral landmarks

        static std::vector<Peak> detectPeaks(const Spectrogram& spec) {
            std::vector<Peak> peaks;
            if (spec.numFrames == 0 || spec.numBins <= MIN_FREQ_BIN) return peaks;

            const size_t T = spec.numFrames;
            const size_t F = spec.numBins;

            // Pass 1: Horizontal sliding-window maximum across frequency bins per frame
            std::vector<std::vector<float>> rowMax(T, std::vector<float>(F, 0.0f));
            MonotonicDeque freqDeque(F);

            for (size_t t = 0; t < T; ++t) {
                freqDeque.clear();
                size_t initEnd = (static_cast<size_t>(FREQ_RADIUS) < F) ? static_cast<size_t>(FREQ_RADIUS) : (F - 1);
                for (size_t f = 0; f <= initEnd; ++f) {
                    freqDeque.push(static_cast<int>(f), spec.magnitudes[t][f]);
                }

                for (size_t f = 0; f < F; ++f) {
                    if (f + FREQ_RADIUS < F && f > 0) {
                        freqDeque.push(static_cast<int>(f + FREQ_RADIUS), spec.magnitudes[t][f + FREQ_RADIUS]);
                    }
                    int minValid = static_cast<int>(f) - FREQ_RADIUS;
                    freqDeque.popExpired(minValid);
                    rowMax[t][f] = freqDeque.maxVal();
                }
            }

            // Pass 2: Vertical sliding-window maximum across time frames per frequency bin
            std::vector<std::vector<float>> max2D(T, std::vector<float>(F, 0.0f));
            MonotonicDeque timeDeque(T);

            for (size_t f = MIN_FREQ_BIN; f < F; ++f) {
                timeDeque.clear();
                size_t initEnd = (static_cast<size_t>(TIME_RADIUS) < T) ? static_cast<size_t>(TIME_RADIUS) : (T - 1);
                for (size_t t = 0; t <= initEnd; ++t) {
                    timeDeque.push(static_cast<int>(t), rowMax[t][f]);
                }

                for (size_t t = 0; t < T; ++t) {
                    if (t + TIME_RADIUS < T && t > 0) {
                        timeDeque.push(static_cast<int>(t + TIME_RADIUS), rowMax[t + TIME_RADIUS][f]);
                    }
                    int minValid = static_cast<int>(t) - TIME_RADIUS;
                    timeDeque.popExpired(minValid);
                    max2D[t][f] = timeDeque.maxVal();
                }
            }

            static constexpr size_t BAND_EDGES[] = { 14, 30, 60, 115, 220, 340, 466 };
            static constexpr size_t NUM_BANDS = 6;

            std::vector<int> lastPeakFrame(F, -1000);
            std::vector<Peak> framePeaks;

            for (size_t t = 0; t < T; ++t) {
                framePeaks.clear();

                float bandMean[NUM_BANDS] = {};
                for (size_t b = 0; b < NUM_BANDS; ++b) {
                    size_t lo = BAND_EDGES[b];
                    size_t hi = (BAND_EDGES[b + 1] < F) ? BAND_EDGES[b + 1] : F;
                    double sum = 0.0;
                    size_t count = (hi > lo) ? (hi - lo) : 1;
                    for (size_t f = lo; f < hi; ++f) {
                        sum += spec.magnitudes[t][f];
                    }
                    bandMean[b] = static_cast<float>(sum / static_cast<double>(count));
                }

                for (size_t b = 0; b < NUM_BANDS; ++b) {
                    size_t lo = BAND_EDGES[b];
                    size_t hi = (BAND_EDGES[b + 1] < F) ? BAND_EDGES[b + 1] : F;
                    float threshold = std::max(NOISE_FLOOR, bandMean[b] * RELATIVE_THRESHOLD);

                    for (size_t f = lo; f < hi; ++f) {
                        float val = spec.magnitudes[t][f];
                        if (val > threshold && val >= max2D[t][f] - 1e-6f) {
                            if (static_cast<int>(t) - lastPeakFrame[f] > TIME_RADIUS) {
                                framePeaks.push_back({ static_cast<uint32_t>(t), static_cast<uint16_t>(f), val });
                                lastPeakFrame[f] = static_cast<int>(t);
                            }
                        }
                    }
                }

                if (framePeaks.size() > MAX_PEAKS_PER_FRAME) {
                    std::partial_sort(framePeaks.begin(), framePeaks.begin() + MAX_PEAKS_PER_FRAME, framePeaks.end(),
                        [](const Peak& a, const Peak& b) { return a.magnitude > b.magnitude; });
                    framePeaks.resize(MAX_PEAKS_PER_FRAME);
                }
                for (const auto& p : framePeaks) {
                    peaks.push_back(p);
                }
            }

            return peaks;
        }
    };

    class FingerprintGenerator {
    public:
        static constexpr uint32_t MIN_DELTA_T = 2;   // ~93 ms after anchor
        static constexpr uint32_t MAX_DELTA_T = 45;  // ~2.1 sec after anchor
        static constexpr size_t FAN_OUT = 6;         // Strongest 6 target peaks per anchor

        // Full 10-bit bin resolution (10.77 Hz/bin): high uniqueness, minimal random collisions
        static uint32_t packKey(uint16_t f1, uint16_t f2, uint16_t dt) {
            return (static_cast<uint32_t>(f1 & 0x3FFu) << 22) |
                (static_cast<uint32_t>(f2 & 0x3FFu) << 12) |
                (static_cast<uint32_t>(dt & 0xFFFu));
        }

        static std::vector<Fingerprint> generate(const std::vector<Peak>& peaks) {
            std::vector<Fingerprint> fps;
            if (peaks.size() < 2) return fps;

            std::vector<Peak> sorted = peaks;
            std::sort(sorted.begin(), sorted.end(), [](const Peak& a, const Peak& b) {
                if (a.timeFrame != b.timeFrame) return a.timeFrame < b.timeFrame;
                return a.freqBin < b.freqBin;
                });

            fps.reserve(sorted.size() * FAN_OUT);
            std::vector<size_t> zoneCandidates;
            zoneCandidates.reserve(128);

            for (size_t i = 0; i < sorted.size(); ++i) {
                const Peak& anchor = sorted[i];
                zoneCandidates.clear();

                for (size_t j = i + 1; j < sorted.size(); ++j) {
                    uint32_t dt = sorted[j].timeFrame - anchor.timeFrame;
                    if (dt < MIN_DELTA_T) continue;
                    if (dt > MAX_DELTA_T) break;
                    zoneCandidates.push_back(j);
                }

                if (zoneCandidates.size() > FAN_OUT) {
                    std::partial_sort(zoneCandidates.begin(),
                        zoneCandidates.begin() + FAN_OUT,
                        zoneCandidates.end(),
                        [&](size_t a, size_t b) { return sorted[a].magnitude > sorted[b].magnitude; });
                    zoneCandidates.resize(FAN_OUT);
                }

                for (size_t idx : zoneCandidates) {
                    const Peak& target = sorted[idx];
                    uint16_t dt = static_cast<uint16_t>(target.timeFrame - anchor.timeFrame);
                    uint32_t key = packKey(anchor.freqBin, target.freqBin, dt);
                    fps.push_back({ key, anchor.timeFrame, anchor.freqBin, target.freqBin, dt });
                }
            }

            return fps;
        }
    };

} // namespace echo