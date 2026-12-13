# ECHO — Audio Fingerprinting & Real-Time Song Recognition Engine

> **Data Structures (CF216) Final Project** · Faculty of Computers & Information Technology, Innovation University (2026/2027)  
> **Team (Group G12):** Saif Eldein Moustafa Ezzat (`25030500`) & Sohaila Wael Mohamed Ghoniem (`25030130`)  
> **Teaching Assistants:** Hedia Refaat & Walaa Mohsen

**ECHO** is a local, zero-dependency **C++20** audio fingerprinting and song recognition engine inspired by Wang (2003). It identifies songs from short, noisy microphone clips or WAV files, pinpoints the exact playback offset, and strictly rejects unknown tracks, silence, and noise instead of guessing.

---

## Key Highlights

- **Pure C++20 Core Engine:** Zero external third-party libraries (no Qt, PortAudio, SQLite, or FFTW).
- **5 Custom Data Structures Built from Scratch:** Verified for parity against C++ STL references.
- **103.8× Measured Speedup:** Custom Inverted Hash Index ($O(Q)$) vs. Linear Scan ($O(N)$) across **643,772** stored postings (**0.061 ms** vs. **6.374 ms**).
- **Live Zero-Install Web Dashboard:** Embedded native Windows Winsock2 HTTP server (`127.0.0.1:8080`) serving a single-file interactive UI (`index.html`) with live microphone capture, Spectrogram, Constellation map, Offset Histogram, full Library CRUD, and live Benchmarking.
- **Honest Decision Logic:** Multi-criteria acceptance gates + RMS silence gate (`< 0.008`) prevent false accepts on quiet rooms or unindexed songs.

---

## Custom Data Structures & Complexity

| # | Data Structure | File | Role in ECHO | Time Complexity | Space Complexity |
|---|---|---|---|---|---|
| 1 | **Monotonic Deque** | `Fingerprint.h` | 2D sliding-window maximum for spectral peak detection | $O(T \cdot F)$ total ($O(1)$ amortized/step) | $O(W)$ |
| 2 | **Inverted Hash Index** | `DataStructures.h` | Open-addressing hash table (MurmurHash3, linear probing, tombstones, 70% auto-rehash) | $O(1)$ avg lookup & insert | $O(K + P)$ |
| 3 | **Offset Histogram** | `DataStructures.h` | 64-bit packed `(trackId, offsetBin) -> votes` hash map for time-alignment voting | $O(1)$ avg update; $O(U)$ pass | $O(U)$ |
| 4 | **Bounded Top-K Min-Heap** | `DataStructures.h` | Array-backed binary min-heap keeping the top $K = 5$ candidates | $O(M \log K)$ | $O(K)$ |
| 5 | **Lock-Free SPSC Ring Buffer** | `DataStructures.h` | Preallocated atomic circular buffer (`acquire`/`release`) transferring live audio between threads | $O(1)$ push & pop (zero locks) | $O(C)$ fixed |

---

## Project Structure

```text
ECHO/
├── ECHO.cpp                 # Entry point: interactive console menu + unit-test & benchmark suite
├── WavIO.h                  # WAV decoder/encoder (8/16/24/32-bit PCM & float) + AudioPreprocessor
├── DSP.h                    # Iterative Radix-2 Cooley-Tukey FFT, Naive DFT, Hann-windowed STFT
├── Fingerprint.h            # MonotonicDeque, 2D PeakDetector, 32-bit FingerprintGenerator
├── DataStructures.h         # InvertedHashIndex, OffsetHistogram, BoundedTopKMinHeap, SPSCRingBuffer
├── RecognitionEngine.h      # Matching, offset voting, 6 acceptance gates, CRUD, binary DB, Linear Scan
├── WebServer.h              # 3-thread LiveAudioPipeline (SPSC Ring Buffer) & Winsock2 HTTP server
├── index.html               # Single-file interactive Web Dashboard (Live Mic, Visuals, CRUD, Benchmark)
└── README.md                # Project documentation
```

---

## How to Build & Run (Windows / Visual Studio)

1. Open `ECHO.sln` in **Visual Studio 2022** (set configuration to **Release | x64**, C++ Standard: **ISO C++20** `/std:c++20`).
2. Place your `.wav` songs inside a `library/` folder next to the project files using the naming format:  
   `Artist - Song Title.wav`
3. Build and run (`Ctrl + F5`).
4. In the console menu:
   - Press **`3`** to scan `library/` and build `echo_library.bin` (only needed once when adding tracks directly to the folder).
   - Press **`1`** to launch the embedded HTTP server.
   - Press **`2`** to run the full console verification & benchmark suite.
5. Open **Chrome** or **Edge** and navigate to:  
   **`http://localhost:8080`**

---

## Verification & Benchmark Summary

| Test / Benchmark | Result | Status |
|---|---|---|
| Custom Radix-2 FFT vs. Naive DFT ($N = 256$) | Max error `4.14e-12` | **PASS** |
| `InvertedHashIndex` vs. `std::unordered_map` (with delete & missing key) | Exact parity | **PASS** |
| `BoundedTopKMinHeap` vs. `std::priority_queue` (1,000 scores) | Exact parity | **PASS** |
| `SPSCRingBuffer` 2-Thread Stress Test (100,000 items) | `0` corrupted | **PASS** |
| Synthetic Noisy 50%-Volume Clip (cut at `2.00s`) | Recognized at `2.00s` | **PASS** |
| Unknown Song, White Noise & Silence Rejection | All rejected (`Not Recognized`) | **PASS** |
| **Live Benchmark** (10 full WAV songs, `643,772` postings, `241` query keys) | **0.061 ms** vs. **6.374 ms** (**103.8× faster**) | **PASS** |