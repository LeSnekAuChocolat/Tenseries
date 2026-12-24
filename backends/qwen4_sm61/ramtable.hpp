/* SPDX-License-Identifier: MPL-2.0 */ // ramtable.hpp - keeps the n-gram table (21.8 GB, read from RAM for every token) in the page cache.
// It is a normal file mapping, not locked memory: a program that really needs the RAM still gets it. A watcher looks once a minute
// and reads missing parts again when they fit. While parts are missing, `cold` is true: the engine then asks for all rows of a token at once.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <condition_variable>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>
struct RamTable {
    static constexpr size_t B = 8 << 20;                        // block of one read
    struct Part { std::string path; const uint8_t* base; size_t off, n; };   // page-aligned base and offset
    std::vector<Part> parts; size_t total = 0; std::atomic<size_t> have{0}; std::atomic<bool> loaded{false}, room{true}; std::atomic<bool>* cold = nullptr;
    void add(const std::string& path, const uint8_t* file_base, size_t off, size_t n) { const size_t a = off & ~(size_t)4095; parts.push_back({path, file_base + a, a, off + n - a}); total += off + n - a; }
    static size_t avail() { FILE* f = fopen("/proc/meminfo", "r"); if (!f) return 0; char l[256]; unsigned long long k = 0; while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %llu", &k) == 1) break; fclose(f); return (size_t)k << 10; }
    bool fits() { const bool r = avail() > total + ((size_t)1 << 30); room = r; return r; }     // MemAvailable counts the table itself as available
    struct Block { int part; size_t o, n; };
    // blocks with a page that is not in memory; sets `have`
    std::vector<Block> missing() { std::vector<Block> v; std::vector<unsigned char> m(B / 4096); size_t in = 0;
        for (int p = 0; p < (int)parts.size(); p++) for (size_t o = 0; o < parts[p].n; o += B) { const size_t n = std::min(B, parts[p].n - o), k = (n + 4095) / 4096;
            if (mincore((void*)(parts[p].base + o), n, m.data())) { in += n; continue; }        // cannot tell: assume it is there
            size_t c = 0; for (size_t i = 0; i < k; i++) c += m[i] & 1; in += c == k ? n : c * 4096; if (c < k) v.push_back({p, o, n}); }
        have = in; return v; }
    void read(const std::vector<Block>& v, int threads, int times, bool count) { std::atomic<size_t> next{0}; std::vector<std::thread> th;
        auto job = [&] { std::vector<char> b(B); std::vector<int> fd; for (auto& p : parts) fd.push_back(open(p.path.c_str(), O_RDONLY));
            for (size_t i; (i = next++) < v.size();) { const Block& k = v[i]; if (fd[k.part] < 0) continue;      // read twice: pages used more than once are kept when other files are read
                for (int t = 0; t < times; t++) for (size_t d = 0; d < k.n;) { const ssize_t r = pread(fd[k.part], b.data(), k.n - d, parts[k.part].off + k.o + d); if (r <= 0) break; d += r; }
                if (count) have += k.n; }
            for (int f : fd) if (f >= 0) close(f); };
        for (int i = 0; i < threads; i++) th.emplace_back(job); for (auto& t : th) t.join(); }
    // background thread: read everything once, then watch
    void start(std::atomic<bool>* c, int every_s) { cold = c; *cold = true; std::thread([this, every_s] {
        const auto t0 = std::chrono::steady_clock::now(); std::vector<Block> all; for (int p = 0; p < (int)parts.size(); p++) for (size_t o = 0; o < parts[p].n; o += B) all.push_back({p, o, std::min(B, parts[p].n - o)});
        const bool f = fits(); read(all, 3, f ? 2 : 1, true); bool ok = missing().empty(); *cold = !ok; loaded = true;
        fprintf(stderr, "engine: n-gram table read in %.0f s, %.1f of %.1f GB in memory%s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), have / 1e9, total / 1e9, f ? "" : " (not enough free RAM for all of it: slower)");
        for (int wait = every_s; every_s > 0;) { std::this_thread::sleep_for(std::chrono::seconds(wait)); const auto v = missing(); const size_t gone = total - have; *cold = gone > 0; const bool fit = fits(); if (v.empty()) { wait = every_s; continue; }
            if (!fit) { wait = std::min(wait * 2, 16 * every_s); continue; }
            read(v, 1, 2, false); const size_t left = missing().size(); *cold = left > 0; if (gone > total / 100) fprintf(stderr, "engine: %.1f GB of the n-gram table had left the memory, read again\n", gone / 1e9);
            wait = gone > total / 50 ? std::min(wait * 2, 16 * every_s) : every_s; } }).detach(); }    // pushed out again and again: try less often
};
