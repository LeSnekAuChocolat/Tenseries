/* SPDX-License-Identifier: MPL-2.0 */ // gguf.hpp — minimal GGUF v3 reader: mmap the file, parse metadata and the tensor table.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gguf {

enum VType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 };

struct Value {
    VType type = U8;
    double num = 0;                 // any scalar
    std::string str;
    VType atype = U8;               // array element type
    std::vector<double> arr;        // numeric / bool arrays
    std::vector<std::string> sarr;  // string arrays
};

struct Tensor {
    std::string name;
    int ndim = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;            // relative to the data section
    const uint8_t* data = nullptr;  // into the mapping
};

struct File {
    int fd = -1;
    size_t size = 0;
    const uint8_t* base = nullptr;
    std::map<std::string, Value> kv;
    std::vector<Tensor> tensors;
    std::map<std::string, size_t> index;

    explicit File(const std::string& path) {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open " + path);
        struct stat st; fstat(fd, &st); size = st.st_size;
        base = (const uint8_t*)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap");
        const uint8_t* p = base;
        auto rd = [&](void* dst, size_t n) { memcpy(dst, p, n); p += n; };
        auto u32 = [&] { uint32_t v; rd(&v, 4); return v; };
        auto u64 = [&] { uint64_t v; rd(&v, 8); return v; };
        auto sstr = [&] { uint64_t n = u64(); std::string s((const char*)p, n); p += n; return s; };
        if (u32() != 0x46554747u) throw std::runtime_error("not a GGUF file");
        const uint32_t ver = u32(); if (ver < 2) throw std::runtime_error("GGUF version < 2");
        const uint64_t nt = u64(), nkv = u64();
        auto scalar = [&](VType t) -> double {
            switch (t) {
                case U8: { uint8_t v; rd(&v, 1); return v; }   case I8: { int8_t v; rd(&v, 1); return v; }
                case U16: { uint16_t v; rd(&v, 2); return v; } case I16: { int16_t v; rd(&v, 2); return v; }
                case U32: { uint32_t v; rd(&v, 4); return v; } case I32: { int32_t v; rd(&v, 4); return v; }
                case F32: { float v; rd(&v, 4); return v; }    case BOOL: { uint8_t v; rd(&v, 1); return v; }
                case U64: { uint64_t v; rd(&v, 8); return (double)v; } case I64: { int64_t v; rd(&v, 8); return (double)v; }
                case F64: { double v; rd(&v, 8); return v; }
                default: throw std::runtime_error("bad scalar type");
            }
        };
        for (uint64_t i = 0; i < nkv; i++) {
            const std::string key = sstr();
            Value v; v.type = (VType)u32();
            if (v.type == STR) v.str = sstr();
            else if (v.type == ARR) {
                v.atype = (VType)u32(); const uint64_t n = u64();
                if (v.atype == STR) { v.sarr.reserve(n); for (uint64_t j = 0; j < n; j++) v.sarr.push_back(sstr()); }
                else { v.arr.reserve(n); for (uint64_t j = 0; j < n; j++) v.arr.push_back(scalar(v.atype)); }
            } else v.num = scalar(v.type);
            kv[key] = std::move(v);
        }
        for (uint64_t i = 0; i < nt; i++) {
            Tensor t; t.name = sstr(); t.ndim = (int)u32();
            for (int d = 0; d < t.ndim; d++) t.ne[d] = (int64_t)u64();
            t.type = u32(); t.offset = u64();
            index[t.name] = tensors.size();
            tensors.push_back(t);
        }
        uint64_t align = 32;
        if (kv.count("general.alignment")) align = (uint64_t)kv["general.alignment"].num;
        const uint64_t hdr = (uint64_t)(p - base);
        const uint64_t data_off = (hdr + align - 1) / align * align;
        for (auto& t : tensors) t.data = base + data_off + t.offset;
    }
    // Give the file's RAM back after the upload: unmap the pages and drop them from the page cache, except bytes [keep, keep + n).
    // The mapping stays valid: a later access reads from disk again.
    void release(const uint8_t* keep = nullptr, size_t n = 0) const {
        const size_t P = 4096, end = (size + P - 1) & ~(P - 1); size_t a = end, b = end;
        if (keep) { a = (size_t)(keep - base) & ~(P - 1); b = ((size_t)(keep - base) + n + P - 1) & ~(P - 1); }
        auto drop = [&](size_t x, size_t y) { if (x < y) { madvise((void*)(base + x), y - x, MADV_DONTNEED); posix_fadvise(fd, x, y - x, POSIX_FADV_DONTNEED); } };
        drop(0, a); drop(b, end);
    }
    ~File() { if (base) munmap((void*)base, size); if (fd >= 0) close(fd); }

    const Tensor& tensor(const std::string& n) const {
        auto it = index.find(n);
        if (it == index.end()) throw std::runtime_error("missing tensor " + n);
        return tensors[it->second];
    }
    bool has(const std::string& n) const { return index.count(n) > 0; }
    double num(const std::string& k) const {
        auto it = kv.find(k); if (it == kv.end()) throw std::runtime_error("missing key " + k); return it->second.num;
    }
    double num(const std::string& k, double def) const { auto it = kv.find(k); return it == kv.end() ? def : it->second.num; }
    const Value& val(const std::string& k) const {
        auto it = kv.find(k); if (it == kv.end()) throw std::runtime_error("missing key " + k); return it->second;
    }
};

} // namespace gguf
