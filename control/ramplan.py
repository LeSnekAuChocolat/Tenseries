# SPDX-License-Identifier: MPL-2.0
"""ramplan.py: worst-case RAM of a deployment and the verdict before its start (fine / tight / refused). Stdlib only.

Worst case W (memory Linux cannot give back) = program + restore points + image encoder on CPU + layers in RAM + experts in RAM
+ video frames + K/V in RAM. Mapped files (Qwen4's n-gram file) are page cache: not in W, but they count against the scope's MemoryMax.
room = MemAvailable - booked (what running engines may still grow, what queued engines need at least) [+ own memory when judged as a restart]
left = room - W.  fine: left >= reserve + 4 GB;  tight: left >= reserve;  refused: left < reserve.
"auto" values (option empty), aimed at "fine": first the model, then 1 GB for video frames, then K/V in RAM up to 8 GB (only as much as the
context can really need in RAM), then the rest of the video frames up to 4 GB.  A value the user has set stays and is only checked.
Nothing here may raise into the control program: plan() catches everything and answers with careful values and notes.
"""
from __future__ import annotations

import math
import os
import struct
import threading

GB = 1024 ** 3
TIGHT_MARGIN_GB = 4.0          # "fine" needs reserve + this
KV_AUTO_MAX_GB = 8.0
VIDEO_MAX_GB, VIDEO_MIN_GB = 4.0, 1.0
MEMMAX_FACTOR, MEMMAX_PLUS_GB = 1.1, 1.0

# Per backend (numbers from the Qwen4 session 2026-12-28 and start logs; base_gb is checked against measured peaks by the real starts):
# base_gb / per_slot_gb: program, CUDA host side, tokenizer, token table, HTTP / restore points and buffers per agent slot.
# snap_env/snap_mb: pinned restore points (Muse). video: takes videos (PE_VIDEO_MAX_MB frames, normal memory while videos are read).
# kv: has K/V in RAM; kv_tok_b: bytes of context per token; kv_ontop: the RAM part comes on top of the pool (Qwen4) instead of inside it (Muse).
# layers: "auto" (tiermem plan_layers) / "set" (only PE_LAYERS_RAM) / None; card_keep_gb: card memory besides weights and the smallest K/V part.
# experts: experts that do not fit on the card stay in pinned RAM; experts_all: all experts are kept in pinned RAM (Cascade);
# exp_cap_env/exp_cap_unit: option for the card part. mapped: env vars of the MODEL / BACKEND entry naming mapped files; cache_want: share of them
# that auto K/V leaves free for their cache.  A catalog backend may override any of these with "ram": {...}.
CAREFUL = {"base_gb": 4.0, "per_slot_gb": 0.25}
ENGINES = {
    "muse_sm61": {"base_gb": 2.5, "per_slot_gb": 0.1, "snap_env": "PE_SNAP_RAM_MB", "snap_mb": 2048, "video": True,
                  "kv": True, "kv_tok_b": 13.4e3, "layers": "auto", "card_keep_gb": 1.7},
    "muse_sm60": {"base_gb": 2.5, "per_slot_gb": 0.1, "snap_env": "PE_SNAP_RAM_MB", "snap_mb": 2048, "video": True,
                  "kv": True, "kv_tok_b": 13.4e3, "layers": "auto", "card_keep_gb": 1.7},
    "muse_tp":   {"base_gb": 3.0, "per_slot_gb": 0.1, "snap_env": "PE_SNAP_RAM_MB", "snap_mb": 2048, "video": True, "stage_gb": 0.06,
                  "kv": True, "kv_tok_b": 13.4e3, "layers": "set", "card_keep_gb": 1.7},
    # restore points 10 x 70 MB per slot; K/V exchange chunks 64 x 2 MB on top of the limit; n-gram file and ~1 GB of embeddings mapped
    "qwen4_sm61": {"base_gb": 3.2, "per_slot_gb": 0.7, "video": True, "kv": True, "kv_tok_b": 11.0e3, "kv_ontop": True, "kv_extra_gb": 0.13,
                   "layers": None, "mapped": ["PE_NGRAM"], "mapped_extra_gb": 1.0, "cache_ssd_gb": 8.0},   # measured: 8 GB of cache cost 7-11 % reading, 0-12 % writing
    # restore points 8 x 36 MB per slot; 10.2 KB of context per token on the card; keep: work buffers, largest expert, 3 staging buffers
    "nemo_sm61": {"base_gb": 3.0, "per_slot_gb": 0.29, "kv": False, "layers": None, "experts": True, "exp_cap_env": "PE_EXP_MB",
                  "exp_cap_unit": 1024 ** 2, "card_tok_b": 10.2e3, "card_keep_gb": 2.9},   # run47: 9.96 GB of experts in RAM, plan with 2.2 said 9.33
    # cascade.cu keeps ALL experts in pinned RAM (g_host for every MoE layer), also those copied to the card
    "cascade_sm61": {"base_gb": 3.0, "per_slot_gb": 0.3, "kv": False, "layers": None, "experts": True, "experts_all": True,
                     "mapped": ["PE_NGRAM"], "cache_want": 0.0},
}
MMPROJ_CPU_FACTOR = 1.3        # encoder on the CPU: weights + work buffers
CARD_KEEP_GB = 1.0
CARD_KV_SHARE = 0.75           # Muse: share of the free card memory assumed for the K/V pool (checked against the "KV pool:" start line)
RAM_TENSORS = ("token_embd.weight",)   # tables the Muse engines keep in RAM (inside base_gb), not on the card

# ---------------------------------------------------------------- GGUF tensor table (sizes from the offsets: no type table needed)
_gguf_cache, _gguf_lock = {}, threading.Lock()


def _rd(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise ValueError("GGUF header cut short")
    return struct.unpack("<" + fmt, b)


def _rstr(f):
    (n,) = _rd(f, "Q")
    if n > 1 << 24:
        raise ValueError("GGUF string too long")
    return f.read(n).decode("utf-8", "replace")


_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _rval(f, t):
    if t in _SCALAR:
        return _rd(f, _SCALAR[t])[0]
    if t == 8:
        return _rstr(f)
    if t == 9:
        (it,) = _rd(f, "I")
        (n,) = _rd(f, "Q")
        if it in _SCALAR:
            f.seek(n * struct.calcsize(_SCALAR[it]), 1)
            return None
        if n > 1 << 26:
            raise ValueError("GGUF array too long")
        for _ in range(n):
            _rval(f, it)
        return None
    raise ValueError(f"GGUF value type {t}")


def gguf_tensors(path):
    """-> {"size": file bytes, "tensors": {name: bytes}}; cached by (path, mtime, size). Raises on an unreadable file."""
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    with _gguf_lock:
        if key in _gguf_cache:
            return _gguf_cache[key]
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        (ver,) = _rd(f, "I")
        if ver < 2:
            raise ValueError(f"GGUF version {ver}")
        nt, nkv = _rd(f, "QQ")
        if nt > 1 << 20 or nkv > 1 << 20:
            raise ValueError("GGUF header implausible")
        align = 32
        for _ in range(nkv):
            k = _rstr(f)
            (t,) = _rd(f, "I")
            v = _rval(f, t)
            if k == "general.alignment" and isinstance(v, int) and v > 0:
                align = v
        info = []
        for _ in range(nt):
            name = _rstr(f)
            (nd,) = _rd(f, "I")
            if nd > 8:
                raise ValueError("GGUF tensor rank implausible")
            f.seek(8 * nd + 4, 1)
            (off,) = _rd(f, "Q")
            info.append((off, name))
        data0 = (f.tell() + align - 1) // align * align
    info.sort()
    ends = [o for o, _ in info[1:]] + [st.st_size - data0]
    r = {"size": st.st_size, "tensors": {n: max(0, e - o) for (o, n), e in zip(info, ends)}}
    with _gguf_lock:
        _gguf_cache[key] = r
    return r


def layer_split(tensors, skip=()):
    """-> (bytes per layer by index, bytes of everything else except the names in skip)"""
    per, rest = {}, 0
    for n, b in tensors.items():
        if n in skip:
            continue
        if n.startswith("blk."):
            try:
                i = int(n.split(".")[1])
            except ValueError:
                rest += b
                continue
            per[i] = per.get(i, 0) + b
        else:
            rest += b
    return [per.get(i, 0) for i in range(max(per) + 1)] if per else [], rest


def rotational(path):
    """True if the file lies on a spinning disk, False if not, None if unknown (a VM shows 0 even with a spinning disk behind the host)."""
    try:
        st = os.stat(path)
        base = f"/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
        for q in (base + "/queue/rotational", base + "/../queue/rotational"):
            if os.path.exists(q):
                with open(q) as f:
                    return f.read().strip() == "1"
    except (OSError, ValueError):
        pass
    return None


def fsize(p):
    try:
        return os.path.getsize(p) if p else 0
    except (OSError, TypeError, ValueError):
        return None


def _f(x, d=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else d
    except (TypeError, ValueError):
        return d


def _i(x, d, lo, hi):
    v = _f(x)
    return d if v is None else int(min(hi, max(lo, v)))


def default_reserve(total_gb):
    """RAM that must stay free when PE_RAM_RESERVE_GB is not set: a quarter of the PC's RAM, at least 3 and at most 6 GB
    (12 GB -> 3, 16 GB -> 4, 24 GB and more -> 6)."""
    try:
        return min(6.0, max(3.0, round(float(total_gb) / 4 * 2) / 2))
    except (TypeError, ValueError):
        return 6.0


def _floor_half(x):
    return math.floor(x * 2) / 2


# ---------------------------------------------------------------- worst case of one deployment
def engine(backend):
    return {**CAREFUL, **ENGINES.get(backend.get("id", ""), {}), **(backend.get("ram") or {})}


def worst_case(spec, backend, model, card_mb=None, kv_gb=None, video_gb=None):
    """-> dict(parts={name: GB}, worst_gb, mapped_gb, cache_want_gb, kv_gb, kv_mode, kv_need_gb, video_gb, video_mode, notes, layers_ram).
    card_mb: memory of the deployment's smallest card, None = unknown. kv_gb / video_gb: use these instead of the options (auto search)."""
    e = engine(backend)
    notes, parts = [], {}
    if backend.get("id") not in ENGINES and not backend.get("ram"):
        notes.append(f"no RAM numbers for backend {backend.get('id')}: careful values used")
    opts = spec.get("options") if isinstance(spec.get("options"), dict) else {}
    opts = {str(k): "" if v is None else str(v) for k, v in opts.items()}
    fixed_env = {**(backend.get("env") or {}), **(model.get("env") or {})}   # files are taken from the catalog only, never from options
    env = {**fixed_env, **opts}
    defaults = backend.get("defaults") or {}
    slots = _i(spec.get("slots", defaults.get("slots", 4)), 4, 1, 64)
    pool = _i(spec.get("pool_tokens", defaults.get("pool_tokens", 0)), 0, 0, 1 << 31)
    ctx_slot = _i(spec.get("ctx_per_slot", 0), 0, 0, 1 << 31)
    parts["program"] = e["base_gb"] + e["per_slot_gb"] * slots + e.get("stage_gb", 0)
    if e.get("snap_env"):
        parts["restore points"] = max(0.0, _f(env.get(e["snap_env"]), e["snap_mb"])) / 1024
    vision = bool(spec.get("vision", True) and model.get("mmproj"))
    enc_cpu = vision and env.get("PE_MMPROJ_CPU", "0") not in ("", "0")
    if enc_cpu:
        s = fsize(model.get("mmproj"))
        if s is None:
            notes.append("image encoder file not readable: counted as 3 GB")
            s = 3 * GB
        parts["image encoder on CPU"] = s * MMPROJ_CPU_FACTOR / GB
    enc_card = (fsize(model.get("mmproj")) or 0) if vision and not enc_cpu else 0
    # video frames
    vmode, vid = "none", 0.0
    if vision and e.get("video"):
        set_v = env.get("PE_VIDEO_MAX_MB", "").strip()
        if video_gb is not None:
            vmode, vid = "auto", video_gb
        elif set_v and set_v.lower() != "auto":
            vmode, vid = "set", max(0.0, _f(set_v, VIDEO_MAX_GB * 1024)) / 1024
        else:
            vmode, vid = "auto", VIDEO_MAX_GB
        if vid:
            parts["video frames"] = vid
    # model file
    tens = None
    try:
        tens = gguf_tensors(model["path"])["tensors"]
    except Exception as ex:   # noqa: BLE001 - never raise into the control plane
        notes.append(f"model header not readable ({type(ex).__name__}): careful values")
    lb, rest = layer_split(tens, RAM_TENSORS if e.get("layers") else ()) if tens else ([], 0)
    weights_card = rest + sum(lb)
    # layers in RAM
    layers_ram = 0
    if e.get("layers"):
        set_v = env.get("PE_LAYERS_RAM", "").strip()
        if set_v:
            n = _i(set_v, 0, 0, 1000)
            if lb:
                layers_ram = min(n, len(lb))
                parts["layers in RAM"] = sum(lb[len(lb) - layers_ram:]) / GB
            else:
                layers_ram = n
                parts["layers in RAM"] = n * 0.25
        elif e["layers"] == "auto":
            if not lb:
                notes.append("layers in RAM: model header unknown, the engine checks free RAM itself before it moves layers")
            elif card_mb is None:
                notes.append("layers in RAM: card memory unknown, the engine checks free RAM itself before it moves layers")
            else:
                free = card_mb * 1024 ** 2 - e.get("card_keep_gb", CARD_KEEP_GB) * GB - enc_card
                need = rest + sum(lb) + 64 * 1024 ** 2
                while need > free and layers_ram < len(lb):
                    layers_ram += 1
                    need -= lb[len(lb) - layers_ram]
                if layers_ram:
                    parts["layers in RAM"] = sum(lb[len(lb) - layers_ram:]) / GB
        weights_card -= sum(lb[len(lb) - layers_ram:]) if lb and layers_ram else 0
    # experts in pinned RAM
    if e.get("experts"):
        exp = sum(b for n, b in (tens or {}).items() if "_exps" in n)
        if not tens:
            s = fsize(model.get("path"))
            parts["experts in RAM"] = (s or 30 * GB) / GB
            notes.append("experts: model header unknown, whole file counted")
        elif e.get("experts_all"):
            parts["experts in RAM"] = exp / GB
        else:
            other = sum(tens.values()) - exp
            kvb = pool * e.get("card_tok_b", 10.5e3)
            margin = _f(env.get("PE_VRAM_MARGIN_MB"), 330) * 1024 ** 2
            if card_mb is None:
                on_card = 0.0
                notes.append("experts: card memory unknown, all counted in RAM")
            else:
                on_card = max(0.0, card_mb * 1024 ** 2 - margin - other - kvb - enc_card - e.get("card_keep_gb", CARD_KEEP_GB) * GB)
                cap = _f(env.get(e.get("exp_cap_env", "PE_EXP_MB")))
                if cap is not None:
                    on_card = min(on_card, max(0.0, cap) * e.get("exp_cap_unit", 1024 ** 2))
            parts["experts in RAM"] = max(0.0, exp - on_card) / GB
    # K/V in RAM: the limit, but never more than the context can need there
    kv_mode, kv, need = "none", 0.0, None
    if e.get("kv"):
        tb = e.get("kv_tok_b", 0)
        if e.get("kv_ontop"):        # Qwen4: pool_tokens lie on the card; RAM only when the slots together can hold more than the pool
            need = max(0, slots * ctx_slot - pool) * tb / GB if ctx_slot else None
        elif card_mb is not None and tens:   # Muse: pool = card part + RAM part
            ncard = max(1, len(spec.get("gpus") or [1]))
            card_kv = max(0.0, ncard * (card_mb * 1024 ** 2 - e.get("card_keep_gb", CARD_KEEP_GB) * GB - enc_card) - weights_card)
            card_kv *= CARD_KV_SHARE                      # careful: sliding-window rings and buffers are not counted above
            need = max(0.0, pool * tb - card_kv) / GB
        v = env.get("PE_KV_RAM_GB", "").strip()
        if kv_gb is not None:
            kv, kv_mode = kv_gb, "auto"
        elif v == "" or v.lower() == "auto":
            kv, kv_mode = KV_AUTO_MAX_GB, "auto"
        else:
            kv, kv_mode = max(0.0, _f(v, KV_AUTO_MAX_GB)), "set"
        if need is not None and kv_mode == "auto":
            kv = min(kv, _floor_half(need + 0.49))
        booked = min(kv, need) if need is not None else kv
        if booked > 0:
            parts["K/V in RAM"] = booked + e.get("kv_extra_gb", 0)
    # mapped files (page cache), only from the catalog
    mapped, want = 0, 0.0
    for var in e.get("mapped") or []:
        p = fixed_env.get(var)
        if p:
            s = fsize(p)
            if s is None:
                notes.append(f"{var} file not readable")
                continue
            mapped += s
            if "cache_ssd_gb" in e:    # cache left free for the file before auto K/V: a part on an SSD, all of it on a spinning disk
                rot = rotational(p)
                want += s / GB if rot is not False else min(s / GB, e["cache_ssd_gb"])
                if rot is None:
                    notes.append(f"drive of the {var} file unknown: its whole size is left free for its cache")
            else:
                want += s / GB * e.get("cache_want", 0)
    if mapped:
        mapped += e.get("mapped_extra_gb", 0) * GB
    w = sum(parts.values())
    return {"parts": {k: round(v, 2) for k, v in parts.items()}, "worst_gb": round(w, 2), "mapped_gb": round(mapped / GB, 2),
            "cache_want_gb": round(want, 2), "kv_gb": kv, "kv_mode": kv_mode, "kv_need_gb": need,
            "has_kv": bool(e.get("kv")), "video_gb": vid, "video_mode": vmode, "layers_ram": layers_ram, "notes": notes}


def memory_max(wc, backend):
    """MemoryMax of the scope: W x 1.1 + 1 GB + mapped files (their cache counts against the limit too). Fallback: the catalog value."""
    try:
        return f"{math.ceil(wc['worst_gb'] * MEMMAX_FACTOR + MEMMAX_PLUS_GB + wc['mapped_gb'])}G"
    except Exception:   # noqa: BLE001
        return backend.get("memory_max", "30G")


def base_gb(spec, backend, model, card_mb=None):
    """What a deployment needs at least: auto values at their smallest (K/V 0, video 1 GB), set values as set. For booking queued starts."""
    try:
        wc = worst_case(spec, backend, model, card_mb)
        return worst_case(spec, backend, model, card_mb, kv_gb=0.0 if wc["kv_mode"] == "auto" else None,
                          video_gb=VIDEO_MIN_GB if wc["video_mode"] == "auto" else None)["worst_gb"]
    except Exception:   # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------- verdict
def plan(spec, backend, model, host, others_gb, reserve_gb, card_mb=None, pending_gb=0.0, users=""):
    """host: {"mem_available_gb", "mem_free_gb"}; others_gb: what running or starting engines may still grow (GB), negative = own memory
    added back (restart). pending_gb: the smallest worst case of enabled models that wait or are not started yet: it only shrinks the auto
    values (K/V, video) of this one, never the verdict (waiting models must not lock each other out). users: names for a refusal message.
    -> dict with verdict fine / tight / refused, the numbers, the auto values and a message. Never raises."""
    try:
        avail = float(host["mem_available_gb"])
        room = avail - others_gb
        wc = worst_case(spec, backend, model, card_mb)
        kv_auto, vid_auto = wc["kv_mode"] == "auto", wc["video_mode"] == "auto"
        if kv_auto or vid_auto:
            base = worst_case(spec, backend, model, card_mb, kv_gb=0.0 if kv_auto else None, video_gb=VIDEO_MIN_GB if vid_auto else None)
            budget = room - max(0.0, pending_gb) - base["worst_gb"] - reserve_gb - TIGHT_MARGIN_GB - base["cache_want_gb"]   # what "fine" still allows
            kv = vid = None
            if kv_auto:
                cap = KV_AUTO_MAX_GB if base["kv_need_gb"] is None else min(KV_AUTO_MAX_GB, _floor_half(base["kv_need_gb"] + 0.49))
                kv = max(0.0, _floor_half(min(cap, budget)))
                budget -= kv if base["kv_need_gb"] is None else min(kv, base["kv_need_gb"])
            if vid_auto:
                vid = VIDEO_MIN_GB + max(0.0, _floor_half(min(VIDEO_MAX_GB - VIDEO_MIN_GB, budget)))
            wc = worst_case(spec, backend, model, card_mb, kv_gb=kv, video_gb=vid)
        left = room - wc["worst_gb"]
        verdict = "fine" if left >= reserve_gb + TIGHT_MARGIN_GB else "tight" if left >= reserve_gb else "refused"
        kvpart = wc["parts"].get("K/V in RAM", 0.0)
        kv_fit = _floor_half(room - (wc["worst_gb"] - kvpart) - reserve_gb) if wc["has_kv"] else None
        parts = ", ".join(f"{k} {v:g}" for k, v in wc["parts"].items())
        free_txt = f"{avail:.1f} GB available" + (f", {others_gb:.1f} GB still booked by running models{' (' + users + ')' if users else ''}" if others_gb > 0.05 else
                                                   f", {-others_gb:.1f} GB of its own counted back" if others_gb < -0.05 else "")
        if verdict == "refused":
            msg = f"not started: worst case {wc['worst_gb']:.1f} GB ({parts}), {free_txt}, {reserve_gb:g} GB must stay free"
            if wc["kv_mode"] == "set" and kvpart > 0:
                msg += f"; K/V in RAM up to {kv_fit:g} GB would fit" if kv_fit > 0 else "; it does not fit even without K/V in RAM"
            if "video frames" in wc["parts"] and left + wc["parts"]["video frames"] >= reserve_gb:   # only when it would really help
                msg += f"; without images and video it needs {wc['parts']['video frames']:g} GB less and would start"
        else:
            msg = f"worst case {wc['worst_gb']:.1f} GB ({parts}), {max(0.0, left):.1f} GB would stay free ({verdict})"
        kvt = None
        if wc["has_kv"]:
            fits_card = wc["kv_need_gb"] is not None and wc["kv_need_gb"] <= 0
            if wc["kv_mode"] == "set":
                kvt = "off (set to 0)" if wc["kv_gb"] == 0 else f"up to {wc['kv_gb']:g} GB (set)"
            elif fits_card:
                kvt = "not needed (the whole context fits on the card)"
            else:
                kvt = "off (no room)" if wc["kv_gb"] == 0 else f"up to {wc['kv_gb']:g} GB (auto)"
        vt = (f"{wc['video_gb']:g} GB" + (" (auto)" if wc["video_mode"] == "auto" else " (set)")) if wc["video_mode"] != "none" else None
        cache = max(0.0, avail - float(host.get("mem_free_gb", avail)))
        return {"verdict": verdict, "worst_gb": wc["worst_gb"], "parts": wc["parts"], "available_gb": round(avail, 1), "cache_gb": round(cache, 1),
                "others_gb": round(others_gb, 1), "left_gb": round(left, 1), "reserve_gb": reserve_gb, "kv_gb": wc["kv_gb"], "kv_mode": wc["kv_mode"],
                "kv_text": kvt, "kv_max_fit_gb": kv_fit, "video_gb": wc["video_gb"], "video_mode": wc["video_mode"], "video_text": vt,
                "mapped_gb": wc["mapped_gb"], "memory_max": memory_max(wc, backend), "notes": wc["notes"], "message": msg}
    except Exception as ex:   # noqa: BLE001 - the control plane must keep running; refuse carefully
        return {"verdict": "refused", "message": f"not started: RAM check failed ({type(ex).__name__}: {ex})", "notes": [], "parts": {},
                "worst_gb": None, "kv_gb": 0.0, "kv_mode": "none", "kv_text": None, "video_gb": 0.0, "video_mode": "none", "video_text": None,
                "memory_max": backend.get("memory_max", "30G") if isinstance(backend, dict) else "30G"}
