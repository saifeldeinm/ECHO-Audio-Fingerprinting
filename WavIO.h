#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace echo {

    constexpr double PI = 3.14159265358979323846;
    constexpr int TARGET_SAMPLE_RATE = 44100;

    // Struct holds normalized mono audio samples in range [-1.0, 1.0]
    struct AudioBuffer {
        std::vector<float> samples;
        int sampleRate = TARGET_SAMPLE_RATE;
        bool ok = false;
        std::string errorMessage;

        double durationSeconds() const {
            if (sampleRate <= 0) return 0.0;
            return static_cast<double>(samples.size()) / static_cast<double>(sampleRate);
        }
    };

    class AudioPreprocessor {
    public:
        // Linear resampling to convert any sample rate to TARGET_SAMPLE_RATE (44.1 kHz)
        static std::vector<float> resampleLinear(const std::vector<float>& input, int srcRate, int dstRate) {
            if (input.empty() || srcRate <= 0 || dstRate <= 0 || srcRate == dstRate) {
                return input;
            }
            double ratio = static_cast<double>(srcRate) / static_cast<double>(dstRate);
            size_t outSize = static_cast<size_t>(std::floor(static_cast<double>(input.size()) / ratio));
            std::vector<float> output(outSize);

            for (size_t i = 0; i < outSize; ++i) {
                double srcPos = static_cast<double>(i) * ratio;
                size_t idx0 = static_cast<size_t>(srcPos);
                size_t idx1 = (idx0 + 1 < input.size()) ? (idx0 + 1) : idx0;
                float frac = static_cast<float>(srcPos - static_cast<double>(idx0));
                output[i] = input[idx0] * (1.0f - frac) + input[idx1] * frac;
            }
            return output;
        }

        // Remove DC offset (centers the waveform around 0.0)
        static void removeDCOffset(std::vector<float>& samples) {
            if (samples.empty()) return;
            double sum = 0.0;
            for (float s : samples) sum += s;
            float mean = static_cast<float>(sum / static_cast<double>(samples.size()));
            for (float& s : samples) s -= mean;
        }
    };

    class WavIO {
    public:
        // Reads a WAV file (8/16/24/32-bit PCM or 32-bit Float, Mono or Stereo)
        // and preprocesses it into 44.1 kHz Mono float samples.
        static AudioBuffer loadWav(const std::string& filepath) {
            AudioBuffer result;
            std::ifstream file(filepath, std::ios::binary);
            if (!file.is_open()) {
                result.errorMessage = "Could not open file: " + filepath;
                return result;
            }

            // 1. Check RIFF / WAVE header
            char riffHeader[12];
            if (!file.read(riffHeader, 12)) {
                result.errorMessage = "File too small to be a valid WAV file.";
                return result;
            }
            if (std::memcmp(riffHeader, "RIFF", 4) != 0 || std::memcmp(riffHeader + 8, "WAVE", 4) != 0) {
                result.errorMessage = "Invalid WAV format (missing RIFF/WAVE header).";
                return result;
            }

            // 2. Scan chunks (handles metadata chunks like LIST/JUNK safely)
            bool hasFmt = false;
            bool hasData = false;
            uint16_t audioFormat = 0;
            uint16_t numChannels = 0;
            uint32_t sampleRate = 0;
            uint16_t bitsPerSample = 0;
            std::vector<uint8_t> rawData;

            while (file.good() && !(hasFmt && hasData)) {
                char chunkId[4];
                uint32_t chunkSize = 0;
                if (!file.read(chunkId, 4)) break;
                if (!file.read(reinterpret_cast<char*>(&chunkSize), 4)) break;

                if (std::memcmp(chunkId, "fmt ", 4) == 0) {
                    if (chunkSize < 16) {
                        result.errorMessage = "Corrupted fmt chunk in WAV file.";
                        return result;
                    }
                    uint32_t byteRate = 0;
                    uint16_t blockAlign = 0;
                    file.read(reinterpret_cast<char*>(&audioFormat), 2);
                    file.read(reinterpret_cast<char*>(&numChannels), 2);
                    file.read(reinterpret_cast<char*>(&sampleRate), 4);
                    file.read(reinterpret_cast<char*>(&byteRate), 4);
                    file.read(reinterpret_cast<char*>(&blockAlign), 2);
                    file.read(reinterpret_cast<char*>(&bitsPerSample), 2);

                    if (chunkSize > 16) {
                        file.seekg(chunkSize - 16, std::ios::cur);
                    }
                    hasFmt = true;
                }
                else if (std::memcmp(chunkId, "data", 4) == 0) {
                    rawData.resize(chunkSize);
                    file.read(reinterpret_cast<char*>(rawData.data()), chunkSize);
                    hasData = true;
                }
                else {
                    // Skip unknown chunk (LIST, JUNK, ID3, etc.)
                    file.seekg(chunkSize, std::ios::cur);
                }

                // WAV chunks are padded to even byte boundaries
                if (chunkSize % 2 == 1) {
                    file.seekg(1, std::ios::cur);
                }
            }

            if (!hasFmt || !hasData || numChannels == 0 || sampleRate == 0 || rawData.empty()) {
                result.errorMessage = "Incomplete or empty WAV file.";
                return result;
            }

            // 3. Decode raw bytes into mono float samples in [-1.0, 1.0]
            size_t bytesPerSample = bitsPerSample / 8;
            if (bytesPerSample == 0) {
                result.errorMessage = "Invalid bitsPerSample in WAV header.";
                return result;
            }
            size_t bytesPerFrame = bytesPerSample * numChannels;
            size_t numFrames = rawData.size() / bytesPerFrame;

            std::vector<float> mono(numFrames, 0.0f);

            for (size_t i = 0; i < numFrames; ++i) {
                float sum = 0.0f;
                for (uint16_t ch = 0; ch < numChannels; ++ch) {
                    size_t offset = i * bytesPerFrame + ch * bytesPerSample;
                    float sample = 0.0f;

                    if (bitsPerSample == 8) {
                        sample = (static_cast<float>(rawData[offset]) - 128.0f) / 128.0f;
                    }
                    else if (bitsPerSample == 16) {
                        int16_t val = 0;
                        std::memcpy(&val, &rawData[offset], 2);
                        sample = static_cast<float>(val) / 32768.0f;
                    }
                    else if (bitsPerSample == 24) {
                        int32_t val = (static_cast<int32_t>(static_cast<int8_t>(rawData[offset + 2])) << 16) |
                            (static_cast<int32_t>(rawData[offset + 1]) << 8) |
                            static_cast<int32_t>(rawData[offset]);
                        sample = static_cast<float>(val) / 8388608.0f;
                    }
                    else if (bitsPerSample == 32 && audioFormat == 3) {
                        std::memcpy(&sample, &rawData[offset], 4);
                    }
                    else if (bitsPerSample == 32) {
                        int32_t val = 0;
                        std::memcpy(&val, &rawData[offset], 4);
                        sample = static_cast<float>(val) / 2147483648.0f;
                    }
                    else {
                        result.errorMessage = "Unsupported bit depth: " + std::to_string(bitsPerSample);
                        return result;
                    }
                    sum += sample;
                }
                mono[i] = sum / static_cast<float>(numChannels);
            }

            // 4. Preprocess: remove DC offset and resample to 44.1 kHz
            AudioPreprocessor::removeDCOffset(mono);
            result.samples = AudioPreprocessor::resampleLinear(mono, static_cast<int>(sampleRate), TARGET_SAMPLE_RATE);
            result.sampleRate = TARGET_SAMPLE_RATE;
            result.ok = true;
            return result;
        }

        // Helper: Saves mono float samples as a standard 16-bit WAV file (useful for unit tests)
        static bool saveWav16Mono(const std::string& filepath, const std::vector<float>& samples, int sampleRate = TARGET_SAMPLE_RATE) {
            std::ofstream file(filepath, std::ios::binary);
            if (!file.is_open()) return false;

            uint32_t dataSize = static_cast<uint32_t>(samples.size() * 2);
            uint32_t riffSize = 36 + dataSize;
            uint16_t audioFormat = 1; // PCM
            uint16_t numChannels = 1;
            uint32_t sr = static_cast<uint32_t>(sampleRate);
            uint32_t byteRate = sr * 2;
            uint16_t blockAlign = 2;
            uint16_t bitsPerSample = 16;
            uint32_t fmtSize = 16;

            file.write("RIFF", 4);
            file.write(reinterpret_cast<const char*>(&riffSize), 4);
            file.write("WAVE", 4);
            file.write("fmt ", 4);
            file.write(reinterpret_cast<const char*>(&fmtSize), 4);
            file.write(reinterpret_cast<const char*>(&audioFormat), 2);
            file.write(reinterpret_cast<const char*>(&numChannels), 2);
            file.write(reinterpret_cast<const char*>(&sr), 4);
            file.write(reinterpret_cast<const char*>(&byteRate), 4);
            file.write(reinterpret_cast<const char*>(&blockAlign), 2);
            file.write(reinterpret_cast<const char*>(&bitsPerSample), 2);
            file.write("data", 4);
            file.write(reinterpret_cast<const char*>(&dataSize), 4);

            for (float s : samples) {
                float clamped = (s > 1.0f) ? 1.0f : ((s < -1.0f) ? -1.0f : s);
                int16_t pcm = static_cast<int16_t>(clamped * 32767.0f);
                file.write(reinterpret_cast<const char*>(&pcm), 2);
            }
            return true;
        }
    };

} // namespace echo