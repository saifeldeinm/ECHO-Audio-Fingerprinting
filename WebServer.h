#pragma once

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")

#include "RecognitionEngine.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace echo {

    // ============================================================================
    // Dedicated Lock-Free Audio Pipeline (Producer -> SPSCRingBuffer -> Worker Thread)
    // ============================================================================
    class LiveAudioPipeline {
    private:
        RecognitionEngine& engine_;
        std::mutex& engineMutex_;

        // Preallocated lock-free ring buffer (~23 sec capacity at 44.1/48 kHz)
        SPSCRingBuffer<float> ringBuffer_;

        std::thread workerThread_;
        std::mutex jobMutex_;
        std::condition_variable jobCv_;
        std::condition_variable doneCv_;

        bool stopRequested_ = false;
        bool jobPending_ = false;
        bool jobFinished_ = false;

        size_t pendingSampleCount_ = 0;
        int pendingSampleRate_ = TARGET_SAMPLE_RATE;
        bool pendingIsFinal_ = false;

        RecognitionResult lastResult_;
        std::vector<float> lastProcessedSamples_;

        static float computeRMS(const std::vector<float>& samples) {
            if (samples.empty()) return 0.0f;
            double sumSq = 0.0;
            for (float s : samples) {
                sumSq += static_cast<double>(s) * static_cast<double>(s);
            }
            return static_cast<float>(std::sqrt(sumSq / static_cast<double>(samples.size())));
        }

        static void applyGentleAGC(std::vector<float>& samples, float rms) {
            if (samples.empty() || rms < 0.008f) return; // Never amplify quiet room noise!
            float maxAbs = 0.0f;
            for (float s : samples) {
                float a = std::fabs(s);
                if (a > maxAbs) maxAbs = a;
            }
            if (maxAbs < 0.02f) return;
            float gain = 0.75f / maxAbs;
            if (gain > 5.0f) gain = 5.0f; // Gentle cap so background hum stays low
            if (gain > 1.05f || gain < 0.90f) {
                for (float& s : samples) {
                    s = std::clamp(s * gain, -1.0f, 1.0f);
                }
            }
        }

        void workerLoop() {
            while (true) {
                size_t countToRead = 0;
                int srcRate = TARGET_SAMPLE_RATE;
                bool isFinal = false;

                {
                    std::unique_lock<std::mutex> lock(jobMutex_);
                    jobCv_.wait(lock, [&]() { return stopRequested_ || jobPending_; });
                    if (stopRequested_) break;

                    countToRead = pendingSampleCount_;
                    srcRate = pendingSampleRate_;
                    isFinal = pendingIsFinal_;
                    jobPending_ = false;
                }

                // Consumer pops samples lock-free from SPSCRingBuffer
                std::vector<float> rawSamples;
                rawSamples.reserve(countToRead);
                ringBuffer_.popBatch(rawSamples, countToRead);

                AudioPreprocessor::removeDCOffset(rawSamples);
                float rms = computeRMS(rawSamples);

                RecognitionResult res;
                std::vector<float> ready;

                // Silence gate: reject quiet room / ambient noise immediately
                if (rms < 0.008f) {
                    res.status = isFinal ? RecognitionStatus::NotRecognized : RecognitionStatus::KeepListening;
                    res.statusText = statusToString(res.status);
                    res.reason = isFinal
                        ? "Audio too quiet (silence or ambient room noise — no music detected)."
                        : "Waiting for audible music signal...";
                    res.queryDurationSec = static_cast<double>(rawSamples.size()) / static_cast<double>(srcRate);
                }
                else {
                    applyGentleAGC(rawSamples, rms);
                    ready = AudioPreprocessor::resampleLinear(rawSamples, srcRate, TARGET_SAMPLE_RATE);
                    std::lock_guard<std::mutex> eLock(engineMutex_);
                    res = engine_.recognizeSamples(ready, true, isFinal, true);
                }

                {
                    std::lock_guard<std::mutex> lock(jobMutex_);
                    lastResult_ = std::move(res);
                    lastProcessedSamples_ = std::move(ready);
                    jobFinished_ = true;
                }
                doneCv_.notify_one();
            }
        }

    public:
        LiveAudioPipeline(RecognitionEngine& engine, std::mutex& engineMutex)
            : engine_(engine), engineMutex_(engineMutex), ringBuffer_(1048576) {
            workerThread_ = std::thread(&LiveAudioPipeline::workerLoop, this);
        }

        ~LiveAudioPipeline() {
            {
                std::lock_guard<std::mutex> lock(jobMutex_);
                stopRequested_ = true;
            }
            jobCv_.notify_one();
            if (workerThread_.joinable()) workerThread_.join();
        }

        // Producer side: pushes incoming PCM samples into SPSCRingBuffer and awaits Worker result
        RecognitionResult processLiveAudio(const float* samples,
            size_t count,
            int sampleRate,
            bool isFinal,
            std::vector<float>& outProcessedSamples) {
            std::unique_lock<std::mutex> lock(jobMutex_);
            ringBuffer_.clear();

            size_t cap = ringBuffer_.capacity();
            size_t toPush = (count > cap) ? cap : count;
            size_t offset = (count > cap) ? (count - cap) : 0;
            size_t pushed = ringBuffer_.pushBatch(samples + offset, toPush);

            pendingSampleCount_ = pushed;
            pendingSampleRate_ = (sampleRate > 0) ? sampleRate : TARGET_SAMPLE_RATE;
            pendingIsFinal_ = isFinal;
            jobFinished_ = false;
            jobPending_ = true;

            jobCv_.notify_one();
            doneCv_.wait(lock, [&]() { return jobFinished_ || stopRequested_; });

            outProcessedSamples = lastProcessedSamples_;
            return lastResult_;
        }

        uint64_t overruns() const { return ringBuffer_.overruns(); }
        size_t bufferCapacity() const { return ringBuffer_.capacity(); }
    };

    // ============================================================================
    // Lightweight Embedded HTTP Server (Zero External Dependencies - Winsock2)
    // ============================================================================
    class EchoWebServer {
    private:
        RecognitionEngine& engine_;
        std::mutex engineMutex_;
        LiveAudioPipeline livePipeline_;

        std::string libraryDir_;
        std::string dbPath_;
        std::string htmlPath_;
        uint16_t port_;

        std::vector<float> lastQuerySamples_;

        static std::string escapeJson(const std::string& s) {
            std::ostringstream o;
            for (unsigned char c : s) {
                switch (c) {
                case '\"': o << "\\\""; break;
                case '\\': o << "\\\\"; break;
                case '\b': o << "\\b"; break;
                case '\f': o << "\\f"; break;
                case '\n': o << "\\n"; break;
                case '\r': o << "\\r"; break;
                case '\t': o << "\\t"; break;
                default:
                    if (c < 0x20) {
                        o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
                    }
                    else {
                        o << static_cast<char>(c);
                    }
                }
            }
            return o.str();
        }

        static std::string urlDecode(const std::string& s) {
            std::string out;
            out.reserve(s.size());
            for (size_t i = 0; i < s.size(); ++i) {
                if (s[i] == '%' && i + 2 < s.size()) {
                    int val = 0;
                    std::istringstream iss(s.substr(i + 1, 2));
                    if (iss >> std::hex >> val) {
                        out.push_back(static_cast<char>(val));
                        i += 2;
                        continue;
                    }
                }
                else if (s[i] == '+') {
                    out.push_back(' ');
                    continue;
                }
                out.push_back(s[i]);
            }
            return out;
        }

        static std::unordered_map<std::string, std::string> parseQueryParams(const std::string& query) {
            std::unordered_map<std::string, std::string> params;
            size_t start = 0;
            while (start < query.size()) {
                size_t amp = query.find('&', start);
                std::string pair = (amp == std::string::npos) ? query.substr(start) : query.substr(start, amp - start);
                size_t eq = pair.find('=');
                if (eq != std::string::npos) {
                    params[urlDecode(pair.substr(0, eq))] = urlDecode(pair.substr(eq + 1));
                }
                if (amp == std::string::npos) break;
                start = amp + 1;
            }
            return params;
        }

        static std::string sanitizeFilename(const std::string& raw) {
            std::string name = std::filesystem::path(raw).filename().string();
            std::string clean;
            for (unsigned char c : name) {
                if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '\"' || c == '<' || c == '>' || c == '|') {
                    clean.push_back('_');
                }
                else if (c >= 0x20) {
                    clean.push_back(static_cast<char>(c));
                }
            }
            if (clean.empty()) clean = "uploaded_track.wav";
            if (clean.size() < 4 || clean.substr(clean.size() - 4) != ".wav") {
                clean += ".wav";
            }
            return clean;
        }

        static bool sendAll(SOCKET sock, const char* data, size_t len) {
            size_t sentTotal = 0;
            while (sentTotal < len) {
                int chunk = static_cast<int>(std::min<size_t>(len - sentTotal, 65536));
                int n = send(sock, data + sentTotal, chunk, 0);
                if (n <= 0) return false;
                sentTotal += static_cast<size_t>(n);
            }
            return true;
        }

        static void sendHttpResponse(SOCKET sock, int statusCode, const std::string& contentType, const std::string& body) {
            std::string statusText = (statusCode == 200) ? "OK" : ((statusCode == 404) ? "Not Found" : "Bad Request");
            std::ostringstream hdr;
            hdr << "HTTP/1.1 " << statusCode << " " << statusText << "\r\n"
                << "Content-Type: " << contentType << "\r\n"
                << "Content-Length: " << body.size() << "\r\n"
                << "Access-Control-Allow-Origin: *\r\n"
                << "Cache-Control: no-store\r\n"
                << "Connection: close\r\n\r\n";
            std::string headerStr = hdr.str();
            sendAll(sock, headerStr.data(), headerStr.size());
            if (!body.empty()) {
                sendAll(sock, body.data(), body.size());
            }
        }

        std::string buildTracksJson() {
            std::lock_guard<std::mutex> lock(engineMutex_);
            auto tracks = engine_.listTracks();
            std::ostringstream js;
            js << std::fixed << std::setprecision(2);
            js << "{"
                << "\"trackCount\":" << engine_.trackCount() << ","
                << "\"uniqueKeys\":" << engine_.uniqueFingerprintKeys() << ","
                << "\"totalPostings\":" << engine_.totalStoredPostings() << ","
                << "\"loadFactor\":" << engine_.indexLoadFactor() << ","
                << "\"ringBufferCapacity\":" << livePipeline_.bufferCapacity() << ","
                << "\"ringBufferOverruns\":" << livePipeline_.overruns() << ","
                << "\"tracks\":[";
            for (size_t i = 0; i < tracks.size(); ++i) {
                if (i > 0) js << ",";
                const auto& t = tracks[i];
                js << "{"
                    << "\"id\":" << t.id << ","
                    << "\"title\":\"" << escapeJson(t.title) << "\","
                    << "\"artist\":\"" << escapeJson(t.artist) << "\","
                    << "\"filename\":\"" << escapeJson(t.filename) << "\","
                    << "\"durationSec\":" << t.durationSec << ","
                    << "\"fingerprintCount\":" << t.fingerprintCount
                    << "}";
            }
            js << "]}";
            return js.str();
        }

        std::string buildRecognitionJson(const RecognitionResult& r) const {
            std::ostringstream js;
            js << std::fixed << std::setprecision(3);
            js << "{"
                << "\"status\":\"" << escapeJson(r.statusText) << "\","
                << "\"reason\":\"" << escapeJson(r.reason) << "\","
                << "\"latencyMs\":" << r.latencyMs << ","
                << "\"queryFingerprints\":" << r.queryFingerprints << ","
                << "\"queryPeaks\":" << r.queryPeaks << ","
                << "\"queryDurationSec\":" << r.queryDurationSec << ","
                << "\"marginRatio\":" << r.marginRatio << ","
                << "\"ringBufferOverruns\":" << livePipeline_.overruns() << ",";

            // Top-K candidates + offset distribution
            js << "\"candidates\":[";
            for (size_t i = 0; i < r.topCandidates.size(); ++i) {
                if (i > 0) js << ",";
                const auto& c = r.topCandidates[i];
                js << "{"
                    << "\"trackId\":" << c.trackId << ","
                    << "\"title\":\"" << escapeJson(c.title) << "\","
                    << "\"artist\":\"" << escapeJson(c.artist) << "\","
                    << "\"dominantOffset\":" << c.dominantOffset << ","
                    << "\"offsetSeconds\":" << c.offsetSeconds << ","
                    << "\"dominantVotes\":" << c.dominantVotes << ","
                    << "\"distinctMatches\":" << c.distinctMatches << ","
                    << "\"totalTrackVotes\":" << c.totalTrackVotes << ","
                    << "\"concentration\":" << c.concentration << ","
                    << "\"timeCoverage\":" << c.timeCoverage << ","
                    << "\"spikeRatio\":" << c.spikeRatio << ","
                    << "\"score\":" << c.score << ","
                    << "\"offsetDistribution\":[";
                for (size_t j = 0; j < c.offsetDistribution.size(); ++j) {
                    if (j > 0) js << ",";
                    js << "{\"offset\":" << c.offsetDistribution[j].offset
                        << ",\"votes\":" << c.offsetDistribution[j].votes << "}";
                }
                js << "]}";
            }
            js << "],";

            // Downsampled Spectrogram (max 96 cols x 64 rows, log-scaled 0..255)
            const auto& spec = r.spectrogram;
            size_t cols = std::min<size_t>(96, spec.numFrames);
            size_t rows = std::min<size_t>(64, spec.numBins > MIN_FREQ_BIN ? (spec.numBins - MIN_FREQ_BIN) : 0);

            js << "\"spectrogram\":{\"cols\":" << cols << ",\"rows\":" << rows
                << ",\"totalFrames\":" << spec.numFrames << ",\"maxBin\":" << spec.numBins << ",\"data\":[";

            if (cols > 0 && rows > 0) {
                std::vector<float> grid(cols * rows, 0.0f);
                float maxLog = 1e-6f;
                for (size_t cx = 0; cx < cols; ++cx) {
                    size_t fStart = (cx * spec.numFrames) / cols;
                    size_t fEnd = std::max(fStart + 1, ((cx + 1) * spec.numFrames) / cols);
                    for (size_t ry = 0; ry < rows; ++ry) {
                        size_t bStart = MIN_FREQ_BIN + (ry * (spec.numBins - MIN_FREQ_BIN)) / rows;
                        size_t bEnd = std::max(bStart + 1, MIN_FREQ_BIN + ((ry + 1) * (spec.numBins - MIN_FREQ_BIN)) / rows);
                        float peakVal = 0.0f;
                        for (size_t t = fStart; t < fEnd && t < spec.numFrames; ++t) {
                            for (size_t b = bStart; b < bEnd && b < spec.numBins; ++b) {
                                if (spec.magnitudes[t][b] > peakVal) peakVal = spec.magnitudes[t][b];
                            }
                        }
                        float lv = std::log1p(peakVal);
                        grid[ry * cols + cx] = lv;
                        if (lv > maxLog) maxLog = lv;
                    }
                }
                for (size_t idx = 0; idx < grid.size(); ++idx) {
                    if (idx > 0) js << ",";
                    int val = static_cast<int>(std::clamp((grid[idx] / maxLog) * 255.0f, 0.0f, 255.0f));
                    js << val;
                }
            }
            js << "]},";

            // Peaks for Constellation view (capped at 350 evenly spaced)
            js << "\"peaks\":[";
            size_t peakStep = std::max<size_t>(1, r.peaks.size() / 350);
            bool firstPeak = true;
            for (size_t i = 0; i < r.peaks.size(); i += peakStep) {
                if (!firstPeak) js << ",";
                firstPeak = false;
                js << "[" << r.peaks[i].timeFrame << "," << r.peaks[i].freqBin << "]";
            }
            js << "],";

            // Anchor-Target links for Constellation view (capped at 300)
            js << "\"links\":[";
            size_t linkStep = std::max<size_t>(1, r.fingerprints.size() / 300);
            bool firstLink = true;
            for (size_t i = 0; i < r.fingerprints.size(); i += linkStep) {
                if (!firstLink) js << ",";
                firstLink = false;
                const auto& fp = r.fingerprints[i];
                js << "[" << fp.anchorTime << "," << fp.f1 << "," << (fp.anchorTime + fp.dt) << "," << fp.f2 << "]";
            }
            js << "]}";

            return js.str();
        }

        std::string loadIndexHtml() const {
            const std::vector<std::string> candidates = {
                htmlPath_,
                "index.html",
                "..\\index.html",
                "..\\..\\index.html"
            };
            for (const auto& p : candidates) {
                std::ifstream f(p, std::ios::binary);
                if (f.is_open()) {
                    std::ostringstream ss;
                    ss << f.rdbuf();
                    return ss.str();
                }
            }
            return "<html><body style='font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:40px;'>"
                "<h2>ECHO Server is Running!</h2>"
                "<p>Could not find <b>index.html</b> in the project folder yet.</p></body></html>";
        }

        void handleClient(SOCKET clientSock) {
            // 1. Read HTTP request headers
            std::string raw;
            raw.reserve(8192);
            char buf[8192];
            size_t headerEnd = std::string::npos;

            while (headerEnd == std::string::npos) {
                int n = recv(clientSock, buf, sizeof(buf), 0);
                if (n <= 0) {
                    closesocket(clientSock);
                    return;
                }
                raw.append(buf, static_cast<size_t>(n));
                headerEnd = raw.find("\r\n\r\n");
                if (raw.size() > 65536 && headerEnd == std::string::npos) {
                    sendHttpResponse(clientSock, 400, "text/plain", "Header too large");
                    closesocket(clientSock);
                    return;
                }
            }

            std::string headerPart = raw.substr(0, headerEnd);
            std::string body = raw.substr(headerEnd + 4);

            size_t firstLineEnd = headerPart.find("\r\n");
            std::string reqLine = (firstLineEnd == std::string::npos) ? headerPart : headerPart.substr(0, firstLineEnd);
            std::istringstream rl(reqLine);
            std::string method, fullTarget;
            rl >> method >> fullTarget;

            size_t contentLength = 0;
            bool expectContinue = false;
            std::string lowerHdr = headerPart;
            std::transform(lowerHdr.begin(), lowerHdr.end(), lowerHdr.begin(),
                [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

            size_t clPos = lowerHdr.find("content-length:");
            if (clPos != std::string::npos) {
                size_t lineEnd = lowerHdr.find("\r\n", clPos);
                std::string valStr = lowerHdr.substr(clPos + 15, (lineEnd == std::string::npos) ? std::string::npos : (lineEnd - clPos - 15));
                try { contentLength = static_cast<size_t>(std::stoull(valStr)); }
                catch (...) { contentLength = 0; }
            }
            if (lowerHdr.find("expect: 100-continue") != std::string::npos) {
                expectContinue = true;
            }

            if (contentLength > 120 * 1024 * 1024) {
                sendHttpResponse(clientSock, 400, "application/json", "{\"error\":\"Payload exceeds 120 MB limit\"}");
                closesocket(clientSock);
                return;
            }

            if (expectContinue && body.size() < contentLength) {
                const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
                sendAll(clientSock, cont, std::strlen(cont));
            }

            // 2. Read remaining request body bytes
            while (body.size() < contentLength) {
                int n = recv(clientSock, buf, sizeof(buf), 0);
                if (n <= 0) break;
                body.append(buf, static_cast<size_t>(n));
            }
            if (body.size() > contentLength && contentLength > 0) {
                body.resize(contentLength);
            }

            std::string path = fullTarget;
            std::string queryStr;
            size_t qPos = fullTarget.find('?');
            if (qPos != std::string::npos) {
                path = fullTarget.substr(0, qPos);
                queryStr = fullTarget.substr(qPos + 1);
            }
            auto params = parseQueryParams(queryStr);

            // 3. Route requests
            if (method == "OPTIONS") {
                sendHttpResponse(clientSock, 200, "text/plain", "");
            }
            else if (method == "GET" && (path == "/" || path == "/index.html")) {
                sendHttpResponse(clientSock, 200, "text/html; charset=utf-8", loadIndexHtml());
            }
            else if (method == "GET" && path == "/api/tracks") {
                sendHttpResponse(clientSock, 200, "application/json; charset=utf-8", buildTracksJson());
            }
            else if (method == "POST" && path == "/api/recognize/live") {
                int sr = TARGET_SAMPLE_RATE;
                bool isFinal = false;
                if (params.count("sr")) { try { sr = std::stoi(params["sr"]); } catch (...) {} }
                if (params.count("final")) isFinal = (params["final"] == "1" || params["final"] == "true");

                size_t numFloats = body.size() / sizeof(float);
                std::vector<float> pcm(numFloats);
                if (numFloats > 0) {
                    std::memcpy(pcm.data(), body.data(), numFloats * sizeof(float));
                }

                std::vector<float> processed;
                RecognitionResult res = livePipeline_.processLiveAudio(pcm.data(), pcm.size(), sr, isFinal, processed);
                {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    if (!processed.empty()) lastQuerySamples_ = std::move(processed);
                }
                sendHttpResponse(clientSock, 200, "application/json; charset=utf-8", buildRecognitionJson(res));
            }
            else if (method == "POST" && path == "/api/recognize/wav") {
                std::string tmpPath = "_temp_echo_query.wav";
                {
                    std::ofstream out(tmpPath, std::ios::binary);
                    out.write(body.data(), static_cast<std::streamsize>(body.size()));
                }
                AudioBuffer audio = WavIO::loadWav(tmpPath);
                std::error_code ec;
                std::filesystem::remove(tmpPath, ec);

                RecognitionResult res;
                if (!audio.ok) {
                    res.status = RecognitionStatus::NotRecognized;
                    res.statusText = "Not Recognized";
                    res.reason = audio.errorMessage;
                }
                else {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    lastQuerySamples_ = audio.samples;
                    res = engine_.recognizeSamples(audio.samples, false, true, true);
                }
                sendHttpResponse(clientSock, 200, "application/json; charset=utf-8", buildRecognitionJson(res));
            }
            else if (method == "POST" && path == "/api/tracks/add") {
                std::string filename = sanitizeFilename(params.count("filename") ? params["filename"] : "track.wav");
                std::string title = params.count("title") ? params["title"] : "";
                std::string artist = params.count("artist") ? params["artist"] : "";

                std::filesystem::create_directories(libraryDir_);
                std::string savePath = (std::filesystem::path(libraryDir_) / filename).string();
                {
                    std::ofstream out(savePath, std::ios::binary);
                    out.write(body.data(), static_cast<std::streamsize>(body.size()));
                }

                uint32_t newId = 0;
                {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    newId = engine_.indexWavFile(savePath, title, artist);
                    if (newId != 0) engine_.saveLibrary(dbPath_);
                }

                if (newId == 0) {
                    std::error_code ec;
                    std::filesystem::remove(savePath, ec);
                    sendHttpResponse(clientSock, 400, "application/json",
                        "{\"ok\":false,\"error\":\"Invalid or unreadable WAV file.\"}");
                }
                else {
                    sendHttpResponse(clientSock, 200, "application/json; charset=utf-8",
                        "{\"ok\":true,\"trackId\":" + std::to_string(newId) + "}");
                }
            }
            else if (method == "POST" && path == "/api/tracks/update") {
                uint32_t id = 0;
                try { id = static_cast<uint32_t>(std::stoul(params["id"])); }
                catch (...) {}
                std::string title = params["title"];
                std::string artist = params["artist"];

                bool ok = false;
                {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    ok = engine_.updateTrackMetadata(id, title, artist);
                    if (ok) engine_.saveLibrary(dbPath_);
                }
                sendHttpResponse(clientSock, ok ? 200 : 404, "application/json",
                    ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"Track not found\"}");
            }
            else if (method == "POST" && path == "/api/tracks/delete") {
                uint32_t id = 0;
                try { id = static_cast<uint32_t>(std::stoul(params["id"])); }
                catch (...) {}

                bool ok = false;
                {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    ok = engine_.deleteTrack(id);
                    if (ok) engine_.saveLibrary(dbPath_);
                }
                sendHttpResponse(clientSock, ok ? 200 : 404, "application/json",
                    ok ? "{\"ok\":true}" : "{\"ok\":false,\"error\":\"Track not found\"}");
            }
            else if (method == "POST" && path == "/api/library/rescan") {
                size_t count = 0;
                {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    engine_ = RecognitionEngine();
                    count = engine_.indexDirectory(libraryDir_);
                    engine_.saveLibrary(dbPath_);
                }
                sendHttpResponse(clientSock, 200, "application/json",
                    "{\"ok\":true,\"indexed\":" + std::to_string(count) + "}");
            }
            else if (method == "POST" && path == "/api/benchmark") {
                std::vector<float> sampleClip;
                {
                    std::lock_guard<std::mutex> lock(engineMutex_);
                    sampleClip = lastQuerySamples_;
                }

                if (sampleClip.empty() && std::filesystem::exists(libraryDir_)) {
                    for (const auto& entry : std::filesystem::directory_iterator(libraryDir_)) {
                        if (entry.is_regular_file() && entry.path().extension() == ".wav") {
                            auto buf = WavIO::loadWav(entry.path().string());
                            if (buf.ok && !buf.samples.empty()) {
                                size_t start = buf.samples.size() / 4;
                                size_t len = std::min<size_t>(TARGET_SAMPLE_RATE * 4, buf.samples.size() - start);
                                sampleClip.assign(buf.samples.begin() + start, buf.samples.begin() + start + len);
                                break;
                            }
                        }
                    }
                }

                if (sampleClip.empty()) {
                    sendHttpResponse(clientSock, 400, "application/json",
                        "{\"error\":\"Run a song query or add a WAV track to library first.\"}");
                }
                else {
                    BenchmarkResult b;
                    {
                        std::lock_guard<std::mutex> lock(engineMutex_);
                        b = engine_.benchmarkIndexVsLinearScan(sampleClip);
                    }
                    std::ostringstream js;
                    js << std::fixed << std::setprecision(3)
                        << "{"
                        << "\"indexLatencyMs\":" << b.indexLatencyMs << ","
                        << "\"linearLatencyMs\":" << b.linearLatencyMs << ","
                        << "\"speedupFactor\":" << b.speedupFactor << ","
                        << "\"totalStoredPostings\":" << b.totalStoredPostings << ","
                        << "\"queryFingerprints\":" << b.queryFingerprints << ","
                        << "\"indexMatchedTitle\":\"" << escapeJson(b.indexMatchedTitle) << "\","
                        << "\"linearMatchedTitle\":\"" << escapeJson(b.linearMatchedTitle) << "\""
                        << "}";
                    sendHttpResponse(clientSock, 200, "application/json; charset=utf-8", js.str());
                }
            }
            else {
                sendHttpResponse(clientSock, 404, "application/json", "{\"error\":\"Endpoint not found\"}");
            }

            closesocket(clientSock);
        }

    public:
        EchoWebServer(RecognitionEngine& engine,
            std::string libraryDir = "library",
            std::string dbPath = "echo_library.bin",
            std::string htmlPath = "index.html",
            uint16_t port = 8080)
            : engine_(engine),
            livePipeline_(engine, engineMutex_),
            libraryDir_(std::move(libraryDir)),
            dbPath_(std::move(dbPath)),
            htmlPath_(std::move(htmlPath)),
            port_(port) {
        }

        void run() {
            WSADATA wsaData{};
            if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
                std::cerr << "[ERROR] Failed to initialize Winsock.\n";
                return;
            }

            SOCKET serverSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            if (serverSock == INVALID_SOCKET) {
                std::cerr << "[ERROR] Could not create socket.\n";
                WSACleanup();
                return;
            }

            BOOL opt = 1;
            setsockopt(serverSock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = htons(port_);

            if (bind(serverSock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
                std::cerr << "[ERROR] Port " << port_ << " is already in use. Close any other ECHO.exe window.\n";
                closesocket(serverSock);
                WSACleanup();
                return;
            }

            if (listen(serverSock, SOMAXCONN) == SOCKET_ERROR) {
                std::cerr << "[ERROR] listen() failed.\n";
                closesocket(serverSock);
                WSACleanup();
                return;
            }

            std::cout << "\n============================================================\n";
            std::cout << "  ECHO Server is LIVE!\n";
            std::cout << "  Open in Chrome / Edge ->  http://localhost:" << port_ << "\n";
            std::cout << "  Press Ctrl+C in this window to stop the server.\n";
            std::cout << "============================================================\n\n";

            while (true) {
                SOCKET clientSock = accept(serverSock, nullptr, nullptr);
                if (clientSock == INVALID_SOCKET) continue;
                handleClient(clientSock);
            }

            closesocket(serverSock);
            WSACleanup();
        }
    };

} // namespace echo