#pragma once

#include "WavIO.h"
#include <cmath>
#include <cstdint>
#include <vector>

namespace echo {

    constexpr size_t FFT_SIZE = 4096;        // ~92.9 ms at 44.1 kHz
    constexpr size_t HOP_SIZE = 2048;        // 50% overlap (~46.4 ms)
    constexpr size_t MIN_FREQ_BIN = 10;      // ~108 Hz (ignores low mic rumble / DC)
    constexpr size_t MAX_FREQ_BIN = 465;     // ~5006 Hz (main musical energy < 5 kHz)

    struct Complex {
        double real = 0.0;
        double imag = 0.0;

        Complex operator+(const Complex& o) const { return { real + o.real, imag + o.imag }; }
        Complex operator-(const Complex& o) const { return { real - o.real, imag - o.imag }; }
        Complex operator*(const Complex& o) const {
            return { real * o.real - imag * o.imag, real * o.imag + imag * o.real };
        }
        double magnitude() const { return std::sqrt(real * real + imag * imag); }
    };

    struct Spectrogram {
        // magnitudes[frameIndex][freqBin], where freqBin is in [0, numBins)
        std::vector<std::vector<float>> magnitudes;
        size_t numFrames = 0;
        size_t numBins = 0;
        int sampleRate = TARGET_SAMPLE_RATE;

        double binToHz(size_t bin) const {
            return (static_cast<double>(bin) * sampleRate) / static_cast<double>(FFT_SIZE);
        }

        double frameToSeconds(size_t frame) const {
            return (static_cast<double>(frame) * HOP_SIZE) / static_cast<double>(sampleRate);
        }
    };

    class FFT {
    public:
        // Custom Iterative Radix-2 Cooley-Tukey FFT
        // Time Complexity: O(N log N) | Space Complexity: O(1) auxiliary (in-place)
        static void radix2FFT(std::vector<Complex>& data) {
            size_t n = data.size();
            if (n <= 1 || (n & (n - 1)) != 0) return; // Requires power of 2

            // 1. Bit-reversal permutation
            for (size_t i = 1, j = 0; i < n; ++i) {
                size_t bit = n >> 1;
                for (; j & bit; bit >>= 1) {
                    j ^= bit;
                }
                j ^= bit;
                if (i < j) {
                    Complex temp = data[i];
                    data[i] = data[j];
                    data[j] = temp;
                }
            }

            // 2. Iterative butterfly stages
            for (size_t len = 2; len <= n; len <<= 1) {
                double angle = -2.0 * PI / static_cast<double>(len);
                Complex wlen{ std::cos(angle), std::sin(angle) };

                for (size_t i = 0; i < n; i += len) {
                    Complex w{ 1.0, 0.0 };
                    size_t half = len >> 1;
                    for (size_t j = 0; j < half; ++j) {
                        Complex u = data[i + j];
                        Complex v = data[i + j + half] * w;
                        data[i + j] = u + v;
                        data[i + j + half] = u - v;
                        w = w * wlen;
                    }
                }
            }
        }

        // Direct Naive DFT (O(N^2)) - Used ONLY in Unit Tests to verify our FFT accuracy
        static std::vector<Complex> naiveDFT(const std::vector<Complex>& input) {
            size_t n = input.size();
            std::vector<Complex> out(n);
            for (size_t k = 0; k < n; ++k) {
                Complex sum{ 0.0, 0.0 };
                for (size_t t = 0; t < n; ++t) {
                    double angle = -2.0 * PI * static_cast<double>(k * t) / static_cast<double>(n);
                    Complex expTerm{ std::cos(angle), std::sin(angle) };
                    sum = sum + (input[t] * expTerm);
                }
                out[k] = sum;
            }
            return out;
        }
    };

    class STFT {
    public:
        // Precomputes a Hann window of size N
        static std::vector<float> makeHannWindow(size_t n) {
            std::vector<float> w(n);
            for (size_t i = 0; i < n; ++i) {
                w[i] = static_cast<float>(0.5 * (1.0 - std::cos((2.0 * PI * i) / static_cast<double>(n - 1))));
            }
            return w;
        }

        // Computes Short-Time Fourier Transform (Spectrogram) using overlapping Hann frames
        static Spectrogram compute(const std::vector<float>& samples, int sampleRate = TARGET_SAMPLE_RATE) {
            Spectrogram spec;
            spec.sampleRate = sampleRate;
            spec.numBins = MAX_FREQ_BIN + 1;

            if (samples.empty()) return spec;

            static const std::vector<float> window = makeHannWindow(FFT_SIZE);

            // Determine frame count (zero-pad if audio is shorter than 1 frame)
            size_t numFrames = 1;
            if (samples.size() > FFT_SIZE) {
                numFrames = (samples.size() - FFT_SIZE) / HOP_SIZE + 1;
            }

            spec.numFrames = numFrames;
            spec.magnitudes.resize(numFrames, std::vector<float>(spec.numBins, 0.0f));

            std::vector<Complex> frameBuf(FFT_SIZE);

            for (size_t f = 0; f < numFrames; ++f) {
                size_t start = f * HOP_SIZE;
                for (size_t i = 0; i < FFT_SIZE; ++i) {
                    float sample = (start + i < samples.size()) ? samples[start + i] : 0.0f;
                    frameBuf[i] = { static_cast<double>(sample * window[i]), 0.0 };
                }

                FFT::radix2FFT(frameBuf);

                for (size_t bin = 0; bin < spec.numBins; ++bin) {
                    spec.magnitudes[f][bin] = static_cast<float>(frameBuf[bin].magnitude());
                }
            }

            return spec;
        }
    };

} // namespace echo