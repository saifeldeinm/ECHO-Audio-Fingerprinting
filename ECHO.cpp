#include "WebServer.h"

#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

    struct TestCand {
        uint32_t id = 0;
        double score = 0.0;
    };

    std::vector<float> makeSyntheticMelody(int seed, double durationSec = 8.0) {
        size_t totalSamples = static_cast<size_t>(echo::TARGET_SAMPLE_RATE * durationSec);
        std::vector<float> audio(totalSamples, 0.0f);
        std::mt19937 rng(seed * 1337 + 7);

        const double scale[] = {
            261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88,
            523.25, 587.33, 659.25, 698.46, 783.99, 880.00, 987.77,
            1046.50, 1174.66, 1318.51, 1567.98, 1760.00, 2093.00
        };
        constexpr size_t SCALE_N = sizeof(scale) / sizeof(scale[0]);

        double stepSec = 0.4;
        size_t numSteps = static_cast<size_t>(durationSec / stepSec);

        for (size_t step = 0; step < numSteps; ++step) {
            double f1 = scale[rng() % SCALE_N];
            double f2 = scale[rng() % SCALE_N];
            double f3 = scale[rng() % SCALE_N];

            size_t start = static_cast<size_t>(step * stepSec * echo::TARGET_SAMPLE_RATE);
            size_t end = std::min(totalSamples, static_cast<size_t>((step + 1) * stepSec * echo::TARGET_SAMPLE_RATE));

            for (size_t i = start; i < end; ++i) {
                double t = static_cast<double>(i) / echo::TARGET_SAMPLE_RATE;
                double localPos = static_cast<double>(i - start) / static_cast<double>(end - start);
                double env = std::sin(echo::PI * localPos);
                double s = env * (0.35 * std::sin(2.0 * echo::PI * f1 * t)
                    + 0.30 * std::sin(2.0 * echo::PI * f2 * t)
                    + 0.25 * std::sin(2.0 * echo::PI * f3 * t));
                audio[i] = static_cast<float>(s);
            }
        }
        return audio;
    }

    void runFullVerificationSuite() {
        std::cout << "\n================ ECHO FULL VERIFICATION SUITE ================\n\n";

        // 1. Custom Radix-2 FFT vs Naive O(N^2) DFT
        const size_t N = 256;
        std::vector<echo::Complex> input(N);
        for (size_t i = 0; i < N; ++i) {
            input[i] = { std::sin(2.0 * echo::PI * 5.0 * i / N) + 0.5 * std::cos(2.0 * echo::PI * 13.0 * i / N), 0.0 };
        }
        auto dftOut = echo::FFT::naiveDFT(input);
        auto fftOut = input;
        echo::FFT::radix2FFT(fftOut);
        double maxErr = 0.0;
        for (size_t i = 0; i < N; ++i) {
            maxErr = std::max(maxErr, (fftOut[i] - dftOut[i]).magnitude());
        }
        std::cout << "[1] Custom FFT vs Naive DFT (max err=" << maxErr << ") : "
            << (maxErr < 1e-6 ? "[PASS]\n" : "[FAIL]\n");

        // 2. InvertedHashIndex vs std::unordered_map
        echo::InvertedHashIndex idx(64);
        std::unordered_map<uint32_t, std::vector<echo::Posting>> refMap;
        std::mt19937 rng(42);
        for (int i = 0; i < 4000; ++i) {
            uint32_t k = rng() % 1200;
            uint32_t tid = (rng() % 15) + 1;
            uint32_t tf = rng() % 2000;
            idx.insert(k, tid, tf);
            refMap[k].push_back({ tid, tf });
        }
        bool idxOk = (idx.uniqueKeys() == refMap.size());
        for (const auto& [k, v] : refMap) {
            const auto* pl = idx.find(k);
            if (!pl || pl->items.size() != v.size()) { idxOk = false; break; }
        }
        std::cout << "[2] InvertedHashIndex vs std::unordered_map    : "
            << (idxOk ? "[PASS]\n" : "[FAIL]\n");

        // 3. BoundedTopKMinHeap vs std::priority_queue
        echo::BoundedTopKMinHeap<TestCand> heap(5);
        std::vector<double> scores;
        for (uint32_t i = 0; i < 1000; ++i) {
            double s = static_cast<double>(rng() % 100000) / 100.0;
            scores.push_back(s);
            heap.push({ i, s });
        }
        auto top5 = heap.extractSortedDescending();
        std::priority_queue<double> pq(scores.begin(), scores.end());
        bool heapOk = (top5.size() == 5);
        for (size_t i = 0; heapOk && i < 5; ++i) {
            if (std::abs(top5[i].score - pq.top()) > 1e-9) heapOk = false;
            pq.pop();
        }
        std::cout << "[3] BoundedTopKMinHeap vs std::priority_queue  : "
            << (heapOk ? "[PASS]\n" : "[FAIL]\n");

        // 4. SPSCRingBuffer 2-Thread Lock-Free Stress Test
        echo::SPSCRingBuffer<int> rb(1024);
        constexpr int ITEMS = 100000;
        bool rbOk = true;
        std::thread prod([&]() {
            for (int i = 0; i < ITEMS; ++i) {
                while (!rb.push(i)) std::this_thread::yield();
            }
            });
        std::thread cons([&]() {
            int val = 0;
            for (int exp = 0; exp < ITEMS; ++exp) {
                while (!rb.pop(val)) std::this_thread::yield();
                if (val != exp) rbOk = false;
            }
            });
        prod.join();
        cons.join();
        std::cout << "[4] SPSCRingBuffer (100k items, 2 threads)     : "
            << (rbOk ? "[PASS]\n" : "[FAIL]\n");

        // 5. End-to-End Noisy Recognition, Unknown Rejection & Linear-Scan Benchmark
        echo::RecognitionEngine testEngine;
        std::vector<std::vector<float>> tracks;
        for (int i = 1; i <= 5; ++i) {
            auto m = makeSyntheticMelody(i, 8.0);
            testEngine.indexSamples(m, "Test Song #" + std::to_string(i), "ECHO Suite");
            tracks.push_back(std::move(m));
        }

        size_t clipStart = static_cast<size_t>(2.0 * echo::TARGET_SAMPLE_RATE);
        size_t clipLen = static_cast<size_t>(3.5 * echo::TARGET_SAMPLE_RATE);
        std::vector<float> noisyClip(clipLen);
        std::uniform_real_distribution<float> noise(-0.10f, 0.10f);
        for (size_t i = 0; i < clipLen; ++i) {
            noisyClip[i] = tracks[2][clipStart + i] * 0.5f + noise(rng);
        }

        auto resHit = testEngine.recognizeSamples(noisyClip);
        bool hitOk = (resHit.status == echo::RecognitionStatus::Recognized &&
            !resHit.topCandidates.empty() && resHit.topCandidates[0].trackId == 3);
        std::cout << "[5] Noisy 50%-Vol Recognition (Expected #3)    : "
            << (hitOk ? "[PASS]" : "[FAIL]");
        if (!resHit.topCandidates.empty()) {
            std::cout << " (Offset=" << std::fixed << std::setprecision(2)
                << resHit.topCandidates[0].offsetSeconds << "s, Votes="
                << resHit.topCandidates[0].dominantVotes << ")";
        }
        std::cout << "\n";

        auto resUnk = testEngine.recognizeSamples(makeSyntheticMelody(99, 4.0));
        std::cout << "[6] Unknown Song Rejection (No Guessing)       : "
            << (resUnk.status == echo::RecognitionStatus::NotRecognized ? "[PASS]\n" : "[FAIL]\n");

        auto bench = testEngine.benchmarkIndexVsLinearScan(noisyClip);
        std::cout << "\n[BENCHMARK] Inverted Hash Index O(Q) vs Linear Scan O(N)\n";
        std::cout << "  Total Stored Postings : " << bench.totalStoredPostings << "\n";
        std::cout << "  Inverted Index Time   : " << std::fixed << std::setprecision(3) << bench.indexLatencyMs << " ms\n";
        std::cout << "  Linear Scan Time      : " << bench.linearLatencyMs << " ms\n";
        std::cout << "  Speedup Factor        : " << std::setprecision(1) << bench.speedupFactor << "x faster\n";
        std::cout << "\n==============================================================\n\n";
    }

    std::string findLibraryDir() {
        if (std::filesystem::exists("library")) return "library";
        if (std::filesystem::exists("..\\library")) return "..\\library";
        std::filesystem::create_directories("library");
        return "library";
    }

} // namespace

int main() {
    const std::string libraryDir = findLibraryDir();
    const std::string dbPath = "echo_library.bin";

    std::cout << "============================================================\n";
    std::cout << "  ECHO: Audio Fingerprinting & Song Recognition Engine\n";
    std::cout << "  C++20 | Custom Data Structures | Local WAV Library\n";
    std::cout << "============================================================\n";

    echo::RecognitionEngine engine;

    // Load saved index if available, otherwise auto-index library/ folder
    if (engine.loadLibrary(dbPath) && engine.trackCount() > 0) {
        std::cout << "[INIT] Loaded saved index (" << dbPath << "): "
            << engine.trackCount() << " tracks, "
            << engine.uniqueFingerprintKeys() << " unique keys, "
            << engine.totalStoredPostings() << " postings.\n";
    }
    else {
        std::cout << "[INIT] Scanning '" << libraryDir << "' folder for .wav files...\n";
        size_t indexed = engine.indexDirectory(libraryDir);
        if (indexed > 0) {
            engine.saveLibrary(dbPath);
            std::cout << "[INIT] Indexed " << indexed << " tracks and saved to " << dbPath << ".\n";
        }
        else {
            std::cout << "[INIT] Library is currently empty. Add .wav files in '" << libraryDir
                << "' or upload them directly from the Web Dashboard!\n";
        }
    }

    while (true) {
        std::cout << "\nSelect Mode:\n"
            << "  [1] Launch ECHO Web Dashboard & Live Microphone (http://localhost:8080)\n"
            << "  [2] Run Full Unit Tests & Linear-Scan Benchmark (Console)\n"
            << "  [3] Rescan '" << libraryDir << "' Folder & Rebuild Index\n"
            << "  [0] Exit\n"
            << "Choice: ";

        int choice = -1;
        if (!(std::cin >> choice)) {
            std::cin.clear();
            std::cin.ignore(10000, '\n');
            continue;
        }

        if (choice == 1) {
            echo::EchoWebServer server(engine, libraryDir, dbPath, "index.html", 8080);
            server.run();
            break;
        }
        else if (choice == 2) {
            runFullVerificationSuite();
        }
        else if (choice == 3) {
            engine = echo::RecognitionEngine();
            size_t count = engine.indexDirectory(libraryDir);
            engine.saveLibrary(dbPath);
            std::cout << "[OK] Rebuilt index: " << count << " tracks, "
                << engine.uniqueFingerprintKeys() << " unique keys, "
                << engine.totalStoredPostings() << " postings.\n";
        }
        else if (choice == 0) {
            break;
        }
    }

    return 0;
}