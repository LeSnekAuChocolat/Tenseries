/* SPDX-License-Identifier: MPL-2.0 */ // Video input for all servers: which files are allowed, limits, readable errors. The library (mtmd) does the rest: it picks the frames and
// turns a video into text tokens (time stamps, markers) and image chunks (one or two frames each), so the engines see nothing but images.
//   server start:   C.chat.allow_video = g_mctx && video::supported(g_mctx);
//   each request:   video::Load v(g_mctx, client gone?);  tokens = tokenize_chat_prompt(..., v.opt());  inside v.run([&] { ... }), which gives the readable reason
//   afterwards:     request->media = v.hold();  reset it when the prompt is read and its frames are gone (slim())
// Env: PE_VIDEO_MAX_MB (default 4096): memory for the frames of all requests together. A request that does not fit now waits, one that never fits is refused.
//      PE_VIDEO_MAX_S (default 600): length of one video in seconds. PE_VIDEO_READ_S (default 300): time to read one. More limits for ffmpeg itself are in ffsafe/
#pragma once
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
const mtmd_helper_video_decoder* mtmd_helper_video_decoder_ffmpeg();   // libmtmd (MTMD_VIDEO=ON); needs ffmpeg and ffprobe in PATH when a video comes
namespace video {
inline long env(const char* n, long d) { const char* e = getenv(n); return e && *e ? atol(e) : d; }
// large blocks (uploads, frames) go back to the system when freed instead of staying with the thread that used them
inline const int blocks = mallopt(M_MMAP_THRESHOLD, 4 << 20);
inline bool in_path(const char* bin) {
    const char* p = getenv("PATH"); if (!p) return false; std::string s = p; size_t a = 0;
    for (;;) { const size_t b = s.find(':', a); const std::string d = s.substr(a, b == std::string::npos ? b : b - a); if (!d.empty() && access((d + "/" + bin).c_str(), X_OK) == 0) return true; if (b == std::string::npos) return false; a = b + 1; }
}
// folder with the two scripts that call ffmpeg / ffprobe with restrictions; next to the program. Missing: no video, no WebP
inline const std::string& safe_dir() {
    static const std::string d = [] { char b[4096]; const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1); std::string s(b, n > 0 ? n : 0); return s.substr(0, s.rfind('/') + 1) + "ffsafe"; }(); return d;
}
// models whose own video layout the library knows
inline bool supported(const mtmd_context* c) { return mtmd_support_vision(c) && mtmd_get_video_config(c, 640, 480, 100, 25.f).tmpl != MTMD_VIDEO_TEMPLATE_DEFAULT; }
// first check, for a clear message; the scripts in ffsafe/ are what keeps ffmpeg from reading playlists, other files or addresses
inline bool container(const unsigned char* b, size_t n) {
    if (n < 16) return false;
    return !memcmp(b + 4, "ftyp", 4) || !memcmp(b, "\x1a\x45\xdf\xa3", 4) || (!memcmp(b, "RIFF", 4) && !memcmp(b + 8, "AVI ", 4));
}
// memory for frames, all requests together. While a request is read: the frames (1 byte per colour value), the floats made of them and the second copy of the floats
// that server_tokens makes; afterwards one copy of the floats, until its prompt is in the KV cache
struct Hold {
    size_t b = 0; Hold() = default; Hold(const Hold&) = delete; ~Hold() { set(0); }
    static std::mutex& mu() { static std::mutex m; return m; } static size_t& used() { static size_t u = 0; return u; }
    void set(size_t n) { const bool less = n < b; { std::lock_guard<std::mutex> l(mu()); used() += n - b; b = n; } if (less) malloc_trim(0); }
    bool grow(size_t n, size_t most) { std::lock_guard<std::mutex> l(mu()); if (used() - b + n > most) return false; used() += n - b; b = n; return true; }
};
// floats of one frame of w x h. Muse 1.5 resizes itself: at most 256 patches of 56 x 56; the others get frames of the final size
inline double floats(const mtmd_video_config& k, double w, double h) {
    if (k.tmpl != MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER) return w * h * 12;
    return std::min(std::ceil(w / 56) * std::ceil(h / 56), 256.) * 56 * 56 * 12;
}
struct Ctx { const mtmd_context* m; std::string err; std::function<bool()> gone; std::unique_lock<std::timed_mutex> lk; std::shared_ptr<Hold> hold; double peak = 0, keep = 0; std::chrono::steady_clock::time_point t0{}; };
inline long ff_seconds() { return env("PE_VIDEO_READ_S", 300); }   // ffsafe/ffmpeg ends itself after this time
// the first n tokens of a prompt with placeholders instead of pixels: for caches, and for prompts that are read and will not be encoded again
template <class T> T slim(const T& p, size_t n) {
    T r(std::vector<llama_token>{}, true); n = std::min(n, p.size());
    for (size_t i = 0; i < n;) { if (p[i] != LLAMA_TOKEN_NULL) { r.push_back(p[i++]); continue; } const auto& ch = p.find_chunk(i); r.push_back_placeholder(ch.get()); i += mtmd_input_chunk_get_n_tokens(ch.get()); }
    return r;
}
struct State { const mtmd_helper_video_decoder* d; void* s; Ctx* c; int n, want, got, slack; bool sure; };   // want, got: frames of the file (the library reads all and skips most)
inline void* open(void* u, const char* path, const unsigned char* buf, size_t len, mtmd_helper_video_stream_info* info) {
    auto& c = *(Ctx*)u; auto fail = [&](const std::string& w) -> void* { c.err = w; return nullptr; };
    if (!buf || !container(buf, len)) return fail("this is not an image or video that can be read (images: JPEG, PNG, WebP, GIF, BMP; videos: MP4, MOV, WebM, MKV, AVI)");
    if (!supported(c.m)) return fail("this model does not support video input");
    if (!in_path("ffmpeg") || !in_path("ffprobe")) return fail("video input needs the programs ffmpeg and ffprobe on the server; on Ubuntu or Debian: sudo apt install ffmpeg");
    if (access((safe_dir() + "/ffmpeg").c_str(), X_OK) || access((safe_dir() + "/ffprobe").c_str(), X_OK)) return fail("video input is not installed completely (folder ffsafe is missing)");
    auto* d = mtmd_helper_video_decoder_ffmpeg(); void* s = d->open((void*)safe_dir().c_str(), path, buf, len, info);
    if (!s || !info->width || !info->height || info->fps <= 0) { if (s) d->close(s); return fail("the video cannot be read"); }
    const double sec = info->duration > 0 ? info->duration : info->n_frames > 0 ? info->n_frames / info->fps : -1;
    const long most = env("PE_VIDEO_MAX_S", 600), mb = env("PE_VIDEO_MAX_MB", 4096);
    if (sec <= 0) { d->close(s); return fail("the length of the video is unknown; please convert it to MP4"); }
    if (sec > most) { d->close(s); return fail("the video is " + std::to_string((long)sec) + " seconds long, the limit is " + std::to_string(most)); }
    // trimmed MP4 files list more pictures than they show: the length counts. Without a count (MKV, WebM) the length may be that of the sound
    const bool sure = info->n_frames > 0; if (sure && info->duration > 0) info->n_frames = std::min<int>(info->n_frames, std::max(1, (int)std::nearbyint(sec * info->fps)));
    if ((double)info->width * info->height > 7680. * 4320) { d->close(s); return fail("the video has " + std::to_string(info->width) + "x" + std::to_string(info->height) + " pixels, the limit is 7680x4320 (8K)"); }
    const int nf = info->n_frames > 0 ? info->n_frames : std::max(1, (int)std::nearbyint(sec * info->fps)); auto k = mtmd_get_video_config(c.m, info->width, info->height, nf, info->fps);
    // few frames: Qwen's rule makes them very large, up to 6,000 tokens a pair, more than the encoder has card memory for. Never larger than the largest photo (about 2,048 tokens; 1080p stays as it is):
    // the library is told a smaller source size, and ffmpeg scales to the size chosen from that
    if (const double px = 2048. * 32 * 32; (double)k.frame_width * k.frame_height > px) {
        const double z = std::sqrt(px / ((double)info->width * info->height)); info->width = std::max(32, (int)(info->width * z)); info->height = std::max(32, (int)(info->height * z));
        k = mtmd_get_video_config(c.m, info->width, info->height, nf, info->fps); }
    const double w = k.frame_width > 0 ? k.frame_width : info->width, h = k.frame_height > 0 ? k.frame_height : info->height, n = k.n_frames > 0 ? k.n_frames : sec * (k.fps > 0 ? k.fps : info->fps), f = floats(k, w, h);
    c.peak += n * (w * h * 3 + 2 * f); c.keep += n * f; const double most_b = mb * 1048576.;
    if (c.peak > most_b) { d->close(s); return fail("the video is too large: " + std::to_string((int)n) + " frames of " + std::to_string((int)w) + "x" + std::to_string((int)h) + "; all videos of this request together need " + std::to_string((long)(c.peak / 1048576)) + " MB of memory, the limit is " + std::to_string(mb) + "; use shorter videos or a lower resolution"); }
    // one request at a time reads videos; it waits until the others leave enough memory. They hold all they need already, so nobody waits for this one
    static std::timed_mutex mu; if (!c.lk.owns_lock()) c.lk = std::unique_lock<std::timed_mutex>(mu, std::defer_lock);
    while (!c.lk.owns_lock() && !c.lk.try_lock_for(std::chrono::milliseconds(200))) if (c.gone && c.gone()) { d->close(s); return fail("the client has left"); }
    if (!c.hold) c.hold = std::make_shared<Hold>();
    while (!c.hold->grow((size_t)c.peak, (size_t)most_b)) { if (c.gone && c.gone()) { d->close(s); return fail("the client has left"); } std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
    c.t0 = std::chrono::steady_clock::now(); fprintf(stderr, "video: %d frames of %dx%d, %.0f MB while reading, then %.0f MB\n", (int)n, (int)w, (int)h, c.peak / 1048576, c.keep / 1048576);
    const int all = info->n_frames > 0 ? info->n_frames : nf; return new State{d, s, &c, (int)n, all, 0, std::max((int)std::ceil(info->fps), all / 50), sure};
}
inline bool start(void* p, uint32_t w, uint32_t h, float fps, bool* picked) { auto& s = *(State*)p; const bool ok = !s.d->start || s.d->start(s.s, w, h, fps, picked); if (picked && *picked) { s.want = s.n; s.slack = 2; } return ok; }
inline bool frame(void* p, unsigned char* rgb, uint32_t w, uint32_t h) { auto& s = *(State*)p; if (s.c->gone && s.c->gone()) { s.c->err = "the client has left"; return false; } if (s.d->read_frame(s.s, rgb, w, h)) { s.got++; return true; }
    if (std::chrono::steady_clock::now() - s.c->t0 > std::chrono::milliseconds(ff_seconds() * 1000 - 500)) s.c->err = "reading the video takes too long; use a shorter video or a lower resolution";   // ended by ffsafe/ffmpeg: not a normal end
    else if (s.got < 1 || s.got * 2 < s.want || (s.sure && s.want - s.got > s.slack)) s.c->err = "only " + std::to_string(s.got) + " of " + std::to_string(s.want) + " frames of the video could be read; the file may be damaged or cut off";
    else if (s.got < s.want) fprintf(stderr, "video: ended after %d of %d frames\n", s.got, s.want);   // up to a second or 2 % less is normal, and more where the sound is longer than the picture
    return false; }
inline void close(void* p) { auto* s = (State*)p; s->d->close(s->s); delete s; }
// one request: the decoder with the checks, and the reason if it said no
struct Load {
    Ctx c; mtmd_helper_video_decoder d{};
    explicit Load(const mtmd_context* m, std::function<bool()> gone = nullptr) { c.m = m; c.gone = std::move(gone); d.open = open; d.start = start; d.read_frame = frame; d.close = close; d.user_data = &c; }
    Load(const Load&) = delete;
    mtmd_helper_init_opt opt() { auto o = mtmd_helper_init_opt_default(); o.video_params.decoder = &d; o.video_params.ffmpeg_bin_dir = safe_dir().c_str(); o.video_params.no_soundtrack = true; return o; }   // bin_dir: still WebP images go to the library's own decoder
    // what the request goes on holding; empty without video
    std::shared_ptr<Hold> hold() { return std::move(c.hold); }
    template <class F> auto run(F f) { try { auto r = f(); if (!c.err.empty()) throw std::invalid_argument(c.err); if (c.hold) c.hold->set((size_t)c.keep); if (c.lk.owns_lock()) c.lk.unlock(); return r; } catch (const std::exception& e) { throw std::invalid_argument(c.err.empty() ? e.what() : c.err); } }
};
}
