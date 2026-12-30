#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""tenseries control plane: one front port for all engines on this machine.

- API key on every endpoint except /health, /monitor and /web/* (Bearer or x-api-key; PE_API_KEY or PE_API_KEY_FILE).
- Proxies the OpenAI / Anthropic / llama-server endpoints to the engine deployment serving the requested model.
- Keeps the last 100 requests (input, output, reasoning, timings) for the monitor page (/monitor).
- Starts / stops the engine processes (one per deployment) on the cards the settings assign, each in a systemd scope
  with MemoryMax (where a systemd user session exists), one at a time and only when the worst case of its RAM leaves PE_RAM_RESERVE_GB free (default: a quarter of the RAM, 3 to 6 GB; ramplan.py).
  K/V in RAM is "auto" unless set: up to 8 GB, as much as still leaves reserve + 4 GB. A refused automatic start is tried again every minute.
- Detects the GPUs (nvidia-smi) and recommends a backend per card from catalog.json.
Stdlib only.
"""
from __future__ import annotations

import collections
import copy
import glob
import http.client
import itertools
import json
import os
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ramplan  # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "VERSION")) as _f:
    VERSION = _f.read().strip()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS_DIR = os.environ.get("PE_MODELS_DIR", os.path.expanduser("~/.local/share/tenseries/models"))
BIN = os.environ.get("PE_BIN_DIR", os.path.join(ROOT, "bin"))
WEB = os.path.join(HERE, "web")
CONF_DIR = os.environ.get("PE_CONF_DIR", os.path.expanduser("~/.config/tenseries"))
CONFIG_PATH = os.path.join(CONF_DIR, "config.json")
MODEL_FILES = os.path.join(CONF_DIR, "model_files.json")   # model id -> {path, mmproj, PE_NGRAM}: files kept elsewhere
LOG_DIR = os.environ.get("PE_LOG_DIR", os.path.join(CONF_DIR, "logs"))
HOST = os.environ.get("PE_HOST", "127.0.0.1")
SPEED_WINDOW_S = 10                              # monitor: speeds are averaged over this time
PORT = int(os.environ.get("PE_PORT", "18100"))
BACKEND_PORT0 = int(os.environ.get("PE_BACKEND_PORT0", "18101"))
RAM_RESERVE_SET = os.environ.get("PE_RAM_RESERVE_GB", "").strip()   # set: used as it is; else a quarter of the RAM, 3 to 6 GB


def reserve_gb():
    try:
        if RAM_RESERVE_SET:
            return float(RAM_RESERVE_SET)
    except ValueError:
        pass
    try:
        with open("/proc/meminfo") as f:
            total = int(f.readline().split()[1]) / 1048576
    except (OSError, ValueError, IndexError):
        return 6.0
    return ramplan.default_reserve(total)
RAM_RETRY_S = 60                                 # a refused automatic start is tried again after this
MAX_RECORDS = 100
CAPTURE_LIMIT = 256 * 1024
STARTED = time.time()
LAST_ACTIVITY = [time.time()]      # last inference request start / end (for /health idle_seconds)

PROXY_POST = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/completion",
              "/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/responses", "/tokenize", "/detokenize",
              "/apply-template", "/v1/embeddings", "/infill"}
GENERATING = {"/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions", "/completion",
              "/v1/messages", "/v1/responses", "/responses", "/infill"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def load_api_key():
    k = os.environ.get("PE_API_KEY", "").strip()
    f = os.environ.get("PE_API_KEY_FILE")
    if not k and f:
        with open(f) as fh:
            k = fh.read().strip()
    if not k:
        sys.exit("pe_control: set PE_API_KEY or PE_API_KEY_FILE (the API is always locked behind a key)")
    return k


API_KEY = load_api_key()


# ---------------------------------------------------------------- catalog, GPUs, recommendations
def load_catalog():
    with open(os.path.join(HERE, "catalog.json")) as f:
        cat = json.load(f)
    for frag in sorted(glob.glob(os.path.join(HERE, "catalog_*.json"))):   # fragments per backend (merged by id)
        try:
            with open(frag) as f:
                part = json.load(f)
        except Exception as e:
            log("catalog fragment", frag, "ignored:", e)
            continue
        if "binary" in part:                   # a bare backend object
            part = {"backends": [part]}
        for key in ("models", "backends"):
            have = {x["id"]: i for i, x in enumerate(cat[key])}
            for x in part.get(key, []):
                if x["id"] in have:
                    cat[key][have[x["id"]]] = x
                else:
                    cat[key].append(x)
    try:
        with open(MODEL_FILES) as f:
            own = json.load(f)
    except (OSError, ValueError):
        own = {}
    for m in cat["models"]:
        o = own.get(m["id"], {})
        for k in ("path", "mmproj"):
            if k in m:
                m[k] = o.get(k) or m[k].replace("{models}", MODELS_DIR)
        for k, v in m.get("env", {}).items():
            m["env"][k] = o.get(k) or v.replace("{models}", MODELS_DIR)
    for b in cat["backends"]:
        b["available"] = os.access(os.path.join(BIN, b["binary"]), os.X_OK)
    for m in cat["models"]:
        m["available"] = all(os.path.exists(p) for p in [m["path"], *m.get("env", {}).values()])
    return cat


GPU_FIELDS = "index,name,compute_cap,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,pci.bus_id"
HELPER_MIN_FREE_MB = int(os.environ.get("PE_HELPER_MIN_FREE_MB", "2000"))   # helper cards (deployment option "helpers"): free memory needed on the card
_gpus = []
_gpus_lock = threading.Lock()


def _num(s):
    try:
        v = float(s)
        return v if v == v and abs(v) != float("inf") else None   # nan / inf are no numbers here
    except (TypeError, ValueError):
        return None


def query_gpus():
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception as e:
        log("nvidia-smi failed:", e)
        return None
    gpus = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 10:
            continue
        gpus.append({"index": int(p[0]), "name": p[1], "cc": p[2], "mem_used_mb": _num(p[3]), "mem_total_mb": _num(p[4]),
                     "util": _num(p[5]), "temp": _num(p[6]), "power_w": _num(p[7]), "power_limit_w": _num(p[8]), "pci": p[9]})
    return gpus


def query_apps():
    """Programs with memory on the cards: [{"pci", "pid", "name", "mb"}]; name is the program name only (no path, no arguments)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    apps = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4 or not p[1].isdigit():
            continue
        name = os.path.basename(p[2].split()[0]) if p[2] and not p[2].startswith("[") else ""
        apps.append({"pci": p[0], "pid": int(p[1]), "name": name[:40], "mb": _num(p[3])})
    return apps


_apps = []


def gpus_snapshot():
    with _gpus_lock:
        return copy.deepcopy(_gpus)


def apps_snapshot():
    with _gpus_lock:
        return copy.deepcopy(_apps)


def gpu_poller():
    global _gpus, _apps
    n = 0
    while True:
        g = query_gpus()
        a = query_apps() if n % 5 == 0 else None   # the process list every 10 s
        with _gpus_lock:
            if g is not None:
                _gpus = g
            if a is not None:
                _apps = a
        n += 1
        time.sleep(2)


FOREIGN_MIN_MB = 600   # memory on a card without a running deployment that is worth a line


def _own_pid(pid, own):
    """True if pid is a deployment's engine (its pid or its process group: engines start in a session of their own)."""
    if pid in own:
        return True
    try:
        return os.getpgid(pid) in own
    except OSError:
        return False


def foreign_use(g, apps, own, assigned):
    """One calm line about memory on card g that no running deployment explains, or None."""
    pci = (g.get("pci") or "").lower()
    def same(a):   # nvidia-smi prints the bus id as 00000000:03:00.0 in both lists, but be lenient about the domain width
        b = (a or "").lower()
        return b == pci or b[-12:] == pci[-12:]
    mine = [a for a in apps if same(a["pci"])]
    other = [a for a in mine if not _own_pid(a["pid"], own)]
    if other:
        by = {}
        for a in other:
            k = a["name"] or "unknown program"
            by[k] = by.get(k, 0) + (a["mb"] or 0)
        parts = [f"{k}, {v / 1024:.1f} GB" if v else k for k, v in sorted(by.items(), key=lambda x: -x[1])]
        return "used by another program (" + "; ".join(parts) + ")"
    used = g.get("mem_used_mb")
    if not assigned and not mine and isinstance(used, (int, float)) and used >= FOREIGN_MIN_MB:
        return f"used by another program (name not visible, {used / 1024:.1f} GB)"
    return None


def installed_idle(cat, deps):
    """Models whose files are on the drive, that a built backend can run, but that no deployment uses."""
    used = {d.spec.get("model") for d in deps}
    out = []
    for m in cat["models"]:
        if not m.get("available") or m["id"] in used:
            continue
        bs = [b for b in cat["backends"] if b.get("available") and m["id"] in b.get("models", [])]
        if bs:
            out.append({"id": m["id"], "name": m.get("name", m["id"]), "backends": [b["id"] for b in bs]})
    return out


def recommended_options(b, g):
    """Recommended values; an option may carry {"recommended_below": {"vram_mb": N, "value": V}} for smaller cards."""
    out = {}
    for o in b.get("options", []):
        low = o.get("recommended_below")
        v = low["value"] if low and (g["mem_total_mb"] or 0) < low["vram_mb"] else o.get("recommended", "")
        if v != "":
            out[o["env"]] = v
    return out


def recommendations(cat, gpus):
    """One entry per card group: the backend built for that compute capability, recommended options and why."""
    recs = []
    pref = cat.get("preferred", {})

    def rank(b):
        order = pref.get(b["cc"], [])
        return order.index(b["id"]) if b["id"] in order else len(order)
    backends = sorted(cat["backends"], key=rank)
    models = {m["id"]: m for m in cat["models"]}
    sm60 = [g for g in gpus if g["cc"] == "6.0"]
    used = set()
    for b in backends:
        if b["cc"] != "6.0" or b["gpu_count"] != 2 or len(sm60) < 2:
            continue
        pair = [g["index"] for g in sm60[:2]]
        for mid in b["models"]:
            recs.append({"gpus": pair, "backend": b["id"], "model": mid, "model_name": models.get(mid, {}).get("name", mid),
                         "options": recommended_options(b, min(sm60[:2], key=lambda c: c["mem_total_mb"] or 0)),
                         "reason": f"{' + '.join(g['name'] for g in sm60[:2])}: two sm_60 cards with fast fp16, "
                                   "split as tensor parallel over both.",
                         "perf": b.get("perf", ""), "primary": not used.intersection(pair)})
            used.update(pair)
    for g in sm60:                               # an sm_60 card without a partner (one card only, or a third one)
        if g["index"] in used:
            continue
        for b in backends:
            if b["cc"] != "6.0" or b["gpu_count"] != 1 or (g["mem_total_mb"] or 0) < b.get("min_vram_mb", 0):
                continue
            for mid in b["models"]:
                recs.append({"gpus": [g["index"]], "backend": b["id"], "model": mid, "model_name": models.get(mid, {}).get("name", mid),
                             "options": recommended_options(b, g),
                             "reason": f"{g['name']}: one sm_60 card with fast fp16. Context that does not fit in video memory goes to RAM.",
                             "perf": b.get("perf", ""), "primary": g["index"] not in used})
                used.add(g["index"])
    for g in gpus:
        if g["cc"] != "6.1":
            continue
        first = True
        for b in backends:
            if b["cc"] != "6.1" or b["gpu_count"] != 1 or (g["mem_total_mb"] or 0) < b.get("min_vram_mb", 0):
                continue
            for mid in b["models"]:
                recs.append({"gpus": [g["index"]], "backend": b["id"], "model": mid, "model_name": models.get(mid, {}).get("name", mid),
                             "options": recommended_options(b, g),
                             "reason": f"{g['name']}: sm_61 with fast int8 (DP4A) and slow fp16, so int8 kernels.",
                             "perf": b.get("perf", ""), "primary": first})
                first = False
    for g in gpus:
        if g["cc"] not in ("6.0", "6.1"):
            recs.append({"gpus": [g["index"]], "backend": None, "model": None, "options": {},
                         "reason": f"{g['name']} (sm_{g['cc'].replace('.', '')}): no backend for this card.", "perf": "", "primary": False})
    return recs


# ---------------------------------------------------------------- config
def default_config(cat, gpus):
    deps, taken = [], set()
    for r in recommendations(cat, gpus):
        if not r["backend"] or not r["primary"] or taken.intersection(r["gpus"]):
            continue
        b = next(x for x in cat["backends"] if x["id"] == r["backend"])
        if not b.get("available") or not next(m for m in cat["models"] if m["id"] == r["model"])["available"]:
            continue
        d = {"id": f"{r['model'].split('-')[0]}-{'-'.join(map(str, r['gpus']))}", "model": r["model"], "backend": r["backend"],
             "gpus": r["gpus"], "enabled": True, "vision": True, "options": dict(r["options"])}
        d.update(b.get("defaults", {}))
        deps.append(d)
        taken.update(r["gpus"])
    return {"deployments": deps}


def validate(cfg, cat, gpus):
    errors = []
    bk = {b["id"]: b for b in cat["backends"]}
    md = {m["id"]: m for m in cat["models"]}
    gp = {g["index"]: g for g in gpus}
    seen_ids, owner = set(), {}
    deps = cfg.get("deployments")
    if not isinstance(deps, list):
        return ["deployments must be a list"]
    for d in deps:
        if not isinstance(d, dict):
            errors.append("every deployment must be an object")
            continue
        did = str(d.get("id", "")).strip()
        if not did or not all(c.isalnum() or c in "-_." for c in did):
            errors.append(f"bad deployment id {did!r} (letters, digits, - _ .)")
            continue
        if did in seen_ids:
            errors.append(f"{did}: duplicate id")
        seen_ids.add(did)
        b, m = bk.get(d.get("backend")), md.get(d.get("model"))
        if not b:
            errors.append(f"{did}: unknown backend {d.get('backend')!r}")
            continue
        if not m:
            errors.append(f"{did}: unknown model {d.get('model')!r}")
            continue
        if m["id"] not in b["models"]:
            errors.append(f"{did}: backend {b['id']} does not run {m['id']}")
        g = d.get("gpus") or []
        if not isinstance(g, list) or len(g) != b["gpu_count"]:
            errors.append(f"{did}: {b['id']} needs exactly {b['gpu_count']} GPU(s)")
        for i in g:
            if i not in gp:
                errors.append(f"{did}: GPU {i} not found")
                continue
            if gp[i]["cc"] != b["cc"]:
                errors.append(f"{did}: GPU {i} ({gp[i]['name']}) is sm_{gp[i]['cc'].replace('.', '')}, {b['id']} needs sm_{b['cc'].replace('.', '')}")
            if (gp[i]["mem_total_mb"] or 0) < b.get("min_vram_mb", 0):
                errors.append(f"{did}: GPU {i} has too little VRAM for {b['id']}")
            if d.get("enabled", True):
                if i in owner:
                    errors.append(f"{did}: GPU {i} is already used by {owner[i]}")
                owner[i] = did
        for p, lo in (("slots", 1), ("pool_tokens", 1), ("ctx_per_slot", 0)):   # ctx_per_slot 0 = the whole pool
            if p in d and (not isinstance(d[p], int) or isinstance(d[p], bool) or d[p] < lo):
                errors.append(f"{did}: {p} must be an integer of at least {lo}")
        if not isinstance(d.get("options", {}), dict):
            errors.append(f"{did}: options must be an object")
            continue
        for p, (lo, hi) in b.get("limits", {}).items():
            v = d.get(p, b.get("defaults", {}).get(p))
            if not isinstance(v, int) or not lo <= v <= hi:
                errors.append(f"{did}: {p} must be an integer in {lo}..{hi}")
        if "helpers" in d and (not isinstance(d["helpers"], bool) or (d["helpers"] and not b["id"].startswith("cascade"))):
            errors.append(f"{did}: helpers must be true or false, and true only for a cascade backend")
        known = {o["env"]: o for o in b.get("options", [])}
        for k, v in (d.get("options") or {}).items():
            o = known.get(k)
            if not o:
                errors.append(f"{did}: unknown option {k}")
                continue
            v = str(v)
            if o["type"] == "bool" and v not in ("0", "1"):
                errors.append(f"{did}: {k} must be 0 or 1")
            elif o["type"] == "number" and v != "":
                x = _num(v)
                if x is None or ("min" in o and x < o["min"]) or ("max" in o and x > o["max"]):
                    errors.append(f"{did}: {o.get('label', k)} must be a number from {o.get('min', 'any')} to {o.get('max', 'any')}")
            elif o["type"] == "choice" and v not in [str(c) for c in o.get("choices", [])]:
                errors.append(f"{did}: {k} must be one of {o.get('choices')}")
    return errors


def save_config(cfg):
    os.makedirs(CONF_DIR, exist_ok=True)
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, CONFIG_PATH)


def _cores(lst):
    return ",".join(map(str, lst))


def cpu_plan(dep_id=None):
    """Core placement (PE_CPU_MAIN / PE_CPU_REST): each deployment's scheduler thread (it spins on the GPU) gets its own
    core, counted down from the highest (the nvidia interrupts land on the low cores); everything else, this control
    plane included, runs on the other cores. PE_CPU_PIN=0 turns it off. Returns (main core of dep_id, rest list)."""
    if os.environ.get("PE_CPU_PIN", "1") != "1":
        return None, None
    allc = sorted(os.sched_getaffinity(0) | set(_ALL_CORES))
    ids = [d["id"] for d in (SUP.config or {}).get("deployments", [])] if "SUP" in globals() else []
    mains = {did: allc[-1 - i] for i, did in enumerate(ids) if i < len(allc) // 2}
    rest = [c for c in allc if c not in mains.values()]
    return mains.get(dep_id), _cores(rest)


_ALL_CORES = list(range(os.cpu_count() or 1))


def mem_info():
    v = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, rest = line.split(":", 1)
            v[k] = int(rest.split()[0]) / 1048576
    return {"mem_total_gb": round(v["MemTotal"], 1), "mem_available_gb": round(v["MemAvailable"], 1), "mem_free_gb": round(v["MemFree"], 1)}


def scope_anon_gb(pid):
    """Process memory of an engine's scope that Linux cannot give back (anon + unevictable + shmem of its cgroup), GB; None if unknown.
    Pinned memory of cudaHostAlloc is charged as shmem. Memory the cgroup does not show makes the booking of the rest careful (too high)."""
    try:
        with open(f"/proc/{pid}/cgroup") as f:
            cg = f.read().strip().split("::", 1)[1]
        st = {}
        with open(f"/sys/fs/cgroup{cg}/memory.stat") as f:
            for line in f:
                k, v = line.split()
                st[k] = int(v)
        return (st.get("anon", 0) + st.get("unevictable", 0) + st.get("shmem", 0)) / ramplan.GB
    except (OSError, IndexError, ValueError):
        return None


OLD_KV_DEFAULT = {"muse_sm61": "8", "muse_sm60": "8", "muse_tp": "8", "qwen4_sm61": "0"}   # PE_KV_RAM_GB defaults before "auto"
NOTICES_PATH = os.path.join(CONF_DIR, "notices.json")


def add_notice(nid, text):
    """A note for the monitor page (closable there; kept in the config dir)."""
    try:
        try:
            with open(NOTICES_PATH) as f:
                cur = json.load(f)
            cur = cur if isinstance(cur, list) else []
        except (OSError, ValueError):
            cur = []
        if not any(isinstance(n, dict) and n.get("id") == nid for n in cur):
            cur.append({"id": nid, "time": time.time(), "text": text})
            tmp = NOTICES_PATH + ".tmp"
            with open(tmp, "w") as f:
                json.dump(cur, f, indent=1)
            os.replace(tmp, NOTICES_PATH)
    except OSError as ex:
        log("notice not saved:", ex)


def notices():
    try:
        with open(NOTICES_PATH) as f:
            cur = json.load(f)
        return [n for n in cur if isinstance(n, dict) and isinstance(n.get("id"), str) and isinstance(n.get("text"), str)] if isinstance(cur, list) else []
    except (OSError, ValueError):
        return []


def migrate_kv_auto(cfg):
    """Once per installation (marker file): K/V in RAM becomes "auto". A saved PE_KV_RAM_GB equal to the old default/recommended value was most
    likely written by "Reset options to recommended", not chosen -> removed. Any other saved value stays and is only checked. A copy of
    config.json is kept first. Qwen4 deployments whose context in RAM was off by default get a note on the monitor page. Never raises."""
    mark = os.path.join(CONF_DIR, "kv-auto-migrated")
    try:
        if os.path.exists(mark):
            return cfg
        deps = cfg.get("deployments") if isinstance(cfg, dict) else None
        changed, qwen_on = [], []
        for d in deps if isinstance(deps, list) else []:
            if not isinstance(d, dict):
                continue
            o = d.get("options")
            o = o if isinstance(o, dict) else {}
            be, did = d.get("backend"), str(d.get("id"))
            old = OLD_KV_DEFAULT.get(be) if isinstance(be, str) else None
            if old is None:
                continue
            saved = str(o["PE_KV_RAM_GB"]).strip() if "PE_KV_RAM_GB" in o else None
            if saved == old:
                del o["PE_KV_RAM_GB"]
                changed.append(did)
            if be == "qwen4_sm61" and saved in (None, "", "0"):
                qwen_on.append(did)
        if changed:
            try:
                if not os.path.exists(CONFIG_PATH + ".before-kv-auto"):   # never overwrite the first copy
                    with open(CONFIG_PATH) as f, open(CONFIG_PATH + ".before-kv-auto", "w") as g:
                        g.write(f.read())
            except OSError as ex:
                log("copy of config.json before the K/V change failed:", ex)
            save_config(cfg)
        how = ("To switch it off again: Settings, the deployment, the option 'RAM for the context of agents' (Muse: 'RAM for context that "
               "does not fit') = 0, save and restart.")
        if changed:
            log(f"K/V in RAM is now 'auto' by default; the old default value saved for {', '.join(changed)} was removed (a value of your own stays; "
                f"copy of the old settings: config.json.before-kv-auto). {how}")
        if qwen_on:
            t = (f"Context in RAM is now on for {', '.join(qwen_on)} (Qwen4): its old setting 0 meant off, the new default is automatic (up to 8 GB "
                 f"if the RAM check allows it). A bit slower when used, no loss. {how}")
            log(t)
            add_notice("kv-auto-qwen4", t)
        with open(mark, "w") as f:
            f.write(time.ctime() + "\n")
    except Exception as ex:   # noqa: BLE001 - an odd config.json must not end the control program here
        log("K/V auto change skipped:", type(ex).__name__, ex)
    return cfg


def sum_others(exclude=None):
    """GB that running or starting deployments (all but exclude) may still grow: their worst case minus what they hold now. -> (GB, names)"""
    others, names = 0.0, []
    for d in list(SUP.deps.values()):
        if d.id == exclude or not d.proc or d.proc.poll() is not None:
            continue
        w = (d.ram or {}).get("worst_gb")
        if w is None:
            continue
        cur = scope_anon_gb(d.proc.pid)
        others += max(0.0, w - (cur if cur is not None else 0.0))
        names.append(d.id)
    return others, names


def sum_pending(exclude=None, cat=None):
    """Smallest worst case (K/V 0, video 1 GB) of the enabled deployments that wait to start (queued or waiting for RAM). It only shrinks the
    auto values of the one that starts: every model first, then K/V and video share the rest. Never part of the verdict."""
    if not cat:
        return 0.0
    with SUP.lock:
        queued = set(SUP.start_queue)
    pend = 0.0
    for d in list(SUP.deps.values()):
        if d.id == exclude or (d.proc and d.proc.poll() is None) or not d.spec.get("enabled", True) or not (d.id in queued or d.ram_wait):
            continue
        b = next((x for x in cat["backends"] if x["id"] == d.spec.get("backend")), None)
        m = next((x for x in cat["models"] if x["id"] == d.spec.get("model")), None)
        if b and m:
            pend += ramplan.base_gb(d.spec, b, m, card_of(d.spec))
    return pend


def plan_draft(draft):
    """Settings page: verdict of each deployment of a (validated) draft, as the real starts would decide in the order of the draft: a running
    one as if restarted, earlier ones that do not run count as started, later enabled ones that do not run only shrink the auto values."""
    out, extra = [], 0.0

    def runs(x):
        dd = SUP.deps.get(x["id"])
        return bool(dd and dd.proc and dd.proc.poll() is None)

    def base_of(x):
        b = next((y for y in SUP.cat["backends"] if y["id"] == x.get("backend")), None)
        m = next((y for y in SUP.cat["models"] if y["id"] == x.get("model")), None)
        return ramplan.base_gb(x, b, m, card_of(x)) if b and m else 0.0
    for i, d in enumerate(draft):
        running = runs(d)
        later = sum(base_of(x) for x in draft[i + 1:] if x.get("enabled", True) and not runs(x))
        r = ram_plan(d, SUP.cat, exclude=d["id"], extra=extra, restart=running, pending=False, pending_gb=later)
        out.append({"id": d["id"], **r})
        if d.get("enabled", True) and not running and r.get("worst_gb") is not None and r["verdict"] != "refused":
            extra += r["worst_gb"]
    return out


def own_gb(did):
    """Memory a running deployment holds now (counted back when it is judged as if restarted)."""
    d = SUP.deps.get(did)
    if not d or not d.proc or d.proc.poll() is not None:
        return 0.0
    return scope_anon_gb(d.proc.pid) or 0.0


def card_of(spec):
    """Total MB of the smallest card of the deployment, None if nvidia-smi gave no number."""
    try:
        g = {x["index"]: x for x in gpus_snapshot() or []}
        mb = [g[i].get("mem_total_mb") for i in spec.get("gpus") or [] if i in g]
        return min(mb) if mb and len(mb) == len(spec.get("gpus") or []) and all(isinstance(x, (int, float)) for x in mb) else None
    except Exception:   # noqa: BLE001
        return None


def ram_plan(spec, cat, exclude=None, extra=0.0, restart=False, pending=True, pending_gb=0.0):
    """Verdict for starting spec now (sum_others books the others). restart: the deployment exclude runs now and is judged as if restarted,
    with what it holds counted back. Never raises."""
    try:
        b = next((x for x in cat["backends"] if x["id"] == spec.get("backend")), None)
        m = next((x for x in cat["models"] if x["id"] == spec.get("model")), None)
        if not b or not m:
            return {"verdict": "refused", "message": "unknown backend or model", "notes": [], "parts": {}, "kv_gb": 0, "kv_mode": "none", "kv_text": None, "worst_gb": None}
        run, names = sum_others(exclude)
        others, card = run + extra - (own_gb(exclude) if restart else 0.0), card_of(spec)
        r = ramplan.plan(spec, b, m, mem_info(), others, reserve_gb(), card, pending_gb=(sum_pending(exclude, cat) if pending else 0.0) + pending_gb, users=", ".join(names))
        if card is None:
            r["notes"] = r.get("notes", []) + ["no card memory from nvidia-smi"]
        return r
    except Exception as ex:   # noqa: BLE001
        return {"verdict": "refused", "message": f"not started: RAM check failed ({type(ex).__name__})", "notes": [], "parts": {}, "kv_gb": 0, "kv_mode": "none", "kv_text": None, "worst_gb": None}


# ---------------------------------------------------------------- deployments (engine processes)
_scopes = None


def scopes_work():
    """Can engines run in a memory-limited systemd scope? Not in containers or without a user session: then without."""
    global _scopes
    if _scopes is None:
        try:
            _scopes = subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True, timeout=15).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _scopes = False
        if not _scopes:
            log("no systemd user session: engines run without a memory limit")
    return _scopes


class Deployment:
    def __init__(self, spec, port):
        self.spec = spec
        self.id = spec["id"]
        self.port = port
        self.key = secrets.token_urlsafe(24)     # per-launch key between this front end and the engine
        self.state = "stopped"
        self.proc = None
        self.started_at = None
        self.ready_s = None
        self.last_error = None
        self.health = {}
        self.inflight = 0
        self.log = collections.deque(maxlen=200)
        self.lock = threading.Lock()
        self.pending_spec = None
        self.samples = collections.deque()       # (time, engine work counters) of the last SPEED_WINDOW_S
        self.speed = {}
        self.swap = {}
        self.ram = None                          # RAM plan of the running process (ramplan.plan at its start)
        self.ram_wait = None                     # refused automatic start: (next try time, message)
        self.stop_gen = 0                        # +1 on every stop: starts asked for before it are dropped

    def measure(self):
        """Speeds over the last SPEED_WINDOW_S: tokens divided by the time the card worked on them (idle time does not count).
        With nothing processed in the window the last speed is kept and marked inactive."""
        c = self.health.get("counters")
        if not c:
            return
        now = time.time()
        if self.samples and c["prefill_us"] + c["decode_us"] < self.samples[-1][1]["prefill_us"] + self.samples[-1][1]["decode_us"]:
            self.samples.clear()                 # engine restarted
        mem = self.health.get("memory") or {}
        c = {**c, "swap_in": mem.get("swapped_in_bytes", 0), "swap_out": mem.get("swapped_out_bytes", 0)}
        self.samples.append((now, c))
        while len(self.samples) > 2 and self.samples[1][0] < now - SPEED_WINDOW_S:
            self.samples.popleft()
        old = self.samples[0][1]
        self.swap = {k: c["swap_" + k] - old.get("swap_" + k, 0) for k in ("in", "out")}   # bytes moved in the window
        for k in ("prefill", "decode"):
            tok, us = c[k + "_tokens"] - old[k + "_tokens"], c[k + "_us"] - old[k + "_us"]
            if tok > 0 and us > 0:
                self.speed[k] = {"tps": round(tok / us * 1e6, 1), "active": True}
            elif k in self.speed:
                self.speed[k] = {**self.speed[k], "active": False}

    def describe(self, cat):
        b = next((x for x in cat["backends"] if x["id"] == self.spec["backend"]), {})
        m = next((x for x in cat["models"] if x["id"] == self.spec["model"]), {})
        h = self.health
        pool = h.get("kv_tokens")
        return {"id": self.id, "model": self.spec["model"], "model_name": m.get("name", self.spec["model"]),
                "aliases": m.get("aliases", []), "backend": self.spec["backend"], "backend_name": b.get("name"),
                "gpus": self.spec["gpus"], "enabled": self.spec.get("enabled", True), "state": self.state, "port": self.port,
                "pid": self.proc.pid if self.proc and self.proc.poll() is None else None,
                "slots": h.get("slots"), "slots_busy": h.get("slots_busy"), "queued": h.get("queued"),
                "kv_pool": pool, "kv_free": (pool - h.get("kv_used_tokens", 0)) if pool else None,
                "pending_prefill_tokens": h.get("pending_prefill_tokens"), "vision": h.get("vision"),
                "active": h.get("active"), "queued_prompts": h.get("queued_prompts") or [], "speed": dict(self.speed),
                "memory": {**h["memory"], "recent": {"seconds": SPEED_WINDOW_S, **self.swap}} if h.get("memory") else None,
                "inflight": self.inflight, "started_at": self.started_at, "ready_s": self.ready_s,
                "last_error": self.last_error, "options": self.spec.get("options", {}), "log_tail": list(self.log)[-40:],
                "ram": self.ram, "ram_wait": self.ram_wait[1] if self.ram_wait else None}

    def argv_env(self, cat):
        b = next(x for x in cat["backends"] if x["id"] == self.spec["backend"])
        m = next(x for x in cat["models"] if x["id"] == self.spec["model"])
        vals = dict(b.get("defaults", {}))
        vals.update({k: self.spec[k] for k in ("pool_tokens", "slots", "ctx_per_slot") if k in self.spec})
        vals.update(model=m["path"], port=self.port, mmproj=m.get("mmproj", "") if self.spec.get("vision", True) and os.path.exists(m.get("mmproj", "")) else "")
        argv = [os.path.join(BIN, b["binary"])] + [str(a).format(**vals) for a in b["argv"]]
        while argv[-1] == "":                    # optional trailing args (e.g. no vision encoder): leave them out
            argv.pop()
        env = dict(os.environ)
        for k in list(env):                      # never leak the front key or stray engine options into an engine
            if k.startswith(("PE_", "PF_")):
                del env[k]
        env.update(b.get("env", {}))
        env.update(m.get("env", {}))
        head = os.path.join(os.path.dirname(BIN), "heads", m["id"])     # trained helper of "Guess the next word", part of the release package; an own one comes first
        own = os.path.expanduser(f"~/.local/state/tenseries/heads/{m['id']}/head.safetensors")
        if os.path.exists(os.path.join(head, "head.safetensors")) and not os.path.exists(own):
            env["PE_DRAFT_DIR"] = head
        env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, self.spec["gpus"])),
                    "PE_API_KEY": self.key, "PE_MODEL_NAME": m["aliases"][0], "PE_ENGINE_NAME": f"tenseries {b['id']}", "PE_MODEL_ALIASES": ",".join(m["aliases"])})
        for k, v in (self.spec.get("options") or {}).items():
            if str(v) != "":
                env[k] = str(v)
        if self.spec.get("helpers") and b["id"].startswith("cascade"):   # helper cards for long prompts (off by default)
            hs, of = self.pick_helpers()
            if hs:
                env.update({"CUDA_VISIBLE_DEVICES": ",".join(map(str, list(self.spec["gpus"]) + hs)), "PE_HELPERS": "1",
                            "PE_HELPERS_OF": ",".join(of), "PE_HELPERS_PORT": str(PORT)})
            log(f"{self.id}: helper cards {hs or 'none'}" + (f" (deployments there: {','.join(of) or '-'})" if hs else ""))
        main, rest = cpu_plan(self.id)
        if main is not None:
            env["PE_CPU_MAIN"], env["PE_CPU_REST"] = str(main), rest
        if not scopes_work():
            return argv, env
        scope = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={b.get('memory_max', '30G')}",
                 "--unit", f"tenseries-{self.id}-{int(time.time())}"]
        return scope + argv, env

    def start(self, cat, manual=True, gen=None):
        """manual: refused at once with the message (an automatic retry that was already running goes on); automatic: refused -> tried again
        by the supervisor every RAM_RETRY_S. gen: the stop generation when the start was asked for; a stop since then wins. -> True if started."""
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return True
            if gen is not None and gen != self.stop_gen:
                return False                     # stop was pressed after this start was asked for
            if not self.spec.get("enabled", True) and not manual:
                self.ram_wait = None
                return False
            argv, env = self.argv_env(cat)
            r = ram_plan(self.spec, cat, exclude=self.id)
            if r["verdict"] == "refused":
                if manual and not self.ram_wait:
                    self.state, self.last_error = "error", r["message"]
                    log(f"{self.id}: {r['message']}")
                elif manual:                     # it was waiting for RAM already: keep trying, and say so
                    self.state, self.last_error = "waiting", r["message"] + f"; still trying again by itself every {RAM_RETRY_S} s"
                    self.ram_wait = (time.time() + RAM_RETRY_S, self.last_error)
                    log(f"{self.id}: {self.last_error}")
                else:
                    first = self.ram_wait is None
                    self.state, self.last_error = "waiting", r["message"] + f"; trying again every {RAM_RETRY_S} s"
                    self.ram_wait = (time.time() + RAM_RETRY_S, self.last_error)
                    if first:
                        log(f"{self.id}: {self.last_error}")
                return False
            if self.ram_wait:
                log(f"{self.id}: enough RAM now, starting")
            self.ram_wait = None
            if r.get("kv_mode") == "auto":
                env["PE_KV_RAM_GB"] = f"{r['kv_gb']:g}"
            if r.get("video_mode") == "auto":
                env["PE_VIDEO_MAX_MB"] = str(int(r["video_gb"] * 1024))
            # the engines' own RAM floors follow the reserve of this check (a value from the catalog or the options stays):
            # PE_RAM_KEEP_GB: Muse layers in RAM (tiermem, whole 10^9 bytes) and K/V pages in RAM (kvpager); PE_SNAP_RAM_LEFT_MB: restore
            # points (common/server.cpp, MiB); PE_FREE_MB: NemoChonk start (MiB). Without the control program the engines keep their 6 GB.
            res = reserve_gb()
            for k, v in (("PE_RAM_KEEP_GB", str(max(1, int(res * ramplan.GB / 1e9)))), ("PE_SNAP_RAM_LEFT_MB", str(int(res * 1024))), ("PE_FREE_MB", str(int(res * 1024)))):
                env.setdefault(k, v)
            if r.get("worst_gb") is not None and "-p" in argv:     # without a scope there is no limit to set
                i = argv.index("-p")
                argv[i + 1] = f"MemoryMax={r['memory_max']}"
            self.ram = r
            log(f"{self.id}: RAM {r['message']}" + (f"; K/V in RAM {r['kv_text']}" if r.get("kv_text") else "") + (f"; video frames {r['video_text']}" if r.get("video_text") else "")
                + (f"; notes: {'; '.join(r['notes'])}" if r.get("notes") else "")
                + (f"; MemoryMax {argv[argv.index('-p') + 1].split('=', 1)[1]}" if "-p" in argv else "; no memory limit"))
            return self._launch(argv, env)

    def pick_helpers(self):
        """Cards an engine with "helpers" may also use: sm_60 or sm_61, not its own, at least HELPER_MIN_FREE_MB free, and every
        deployment on the card ready (measured then) or none there at all. In doubt (a deployment on it starting, stopped or failed) the card stays out."""
        hs, of = [], []
        for g in query_gpus() or []:   # fresh, not the poller's snapshot: a deployment that just became ready may not show its memory there yet
            idx = g["index"]
            if idx in self.spec["gpus"] or str(g.get("cc")) not in ("6.0", "6.1") or g.get("mem_total_mb") is None or g.get("mem_used_mb") is None:   # helper kernels exist for sm_60 / sm_61 only
                continue
            owners = [d for d in SUP.deps.values() if d is not self and idx in d.spec["gpus"] and d.spec.get("enabled", True)]
            if any(d.state != "ready" for d in owners) or g["mem_total_mb"] - g["mem_used_mb"] < HELPER_MIN_FREE_MB:
                continue
            hs.append(idx)
            of += [d.id for d in owners if d.id not in of]
        return hs, of

    def _reader(self, proc, logf):
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            self.log.append(line)
            logf.write(line + "\n")
            logf.flush()
        logf.close()

    def _launch(self, argv, env):
        if True:   # called with self.lock held
            exe = argv.index("--unit") + 2 if "--unit" in argv else 0
            os.makedirs(LOG_DIR, exist_ok=True)
            logf = open(os.path.join(LOG_DIR, f"{self.id}.log"), "a")
            logf.write(f"\n==== {time.ctime()} start: {' '.join(argv)}\n")
            self.log.append("starting: " + " ".join(argv[exe:]))
            self.health, self.last_error, self.ready_s = {}, None, None
            self.samples.clear()
            self.speed = {}
            self.key = secrets.token_urlsafe(24)
            env["PE_API_KEY"] = self.key
            self.proc = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            threading.Thread(target=self._reader, args=(self.proc, logf), daemon=True).start()
            with open(self.pidfile(), "w") as f:
                f.write(f"{self.proc.pid} {argv[exe]}\n")
            self.state, self.started_at = "starting", time.time()
            log(f"{self.id}: started pid {self.proc.pid} on GPU {self.spec['gpus']} port {self.port}")
            return True

    def pidfile(self):
        return os.path.join(CONF_DIR, "run", f"{self.id}.pid")

    @staticmethod
    def reap_stale(pidfile):
        """An engine left running by an earlier control plane (crash, kill -9) still holds its cards: stop it."""
        try:
            with open(pidfile) as f:
                pid_s, exe = f.read().split(maxsplit=1)
            pid = int(pid_s)
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().split(b"\0")[0].decode()
        except (OSError, ValueError):
            return
        if cmd != exe.strip():
            return                                # pid reused by something else
        log(f"stopping engine pid {pid} ({os.path.basename(pidfile)}) left by an earlier run")
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(60):
                time.sleep(0.5)
                os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def stop(self, timeout=30):
        with self.lock:
            p = self.proc
            if not p or p.poll() is not None:
                self.state = "stopped"
                return
            self.state = "stopping"
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            log(f"{self.id}: no exit after {timeout}s, killing")
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(10)
        with self.lock:
            self.state, self.health = "stopped", {}
        log(f"{self.id}: stopped")

    def poll(self):
        p = self.proc
        if not p:
            return
        rc = p.poll()
        if rc is not None:
            if self.state in ("starting", "ready"):
                self.state = "error"
                tail = [l for l in self.log if l.strip()][-3:]
                self.last_error = f"engine exited with code {rc}" + (": " + " | ".join(tail) if tail else "")
                log(f"{self.id}: {self.last_error}")
            self.health = {}
            return
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
            c.request("GET", "/health", headers={"Authorization": f"Bearer {self.key}"})
            r = c.getresponse()
            body = r.read()
            c.close()
            if r.status == 200:
                self.health = json.loads(body)
                self.measure()
                if self.state == "starting":
                    self.ready_s = round(time.time() - self.started_at, 1)
                    log(f"{self.id}: ready after {self.ready_s} s")
                if self.state in ("starting", "error"):
                    self.state = "ready"
        except (OSError, ValueError, http.client.HTTPException):
            if self.state == "ready":
                self.health = {}


class Supervisor:
    def __init__(self):
        self.cat = load_catalog()
        self.lock = threading.RLock()
        self.deps: dict[str, Deployment] = {}
        self.ports = itertools.count(BACKEND_PORT0)
        self.start_queue = collections.deque()
        self.manual = set()                      # queued starts asked for by a person (refused at once instead of retried)
        self.req_gen = {}                        # deployment -> its stop generation when the start was asked for
        self.wake = threading.Event()
        self.config = None

    def load(self):
        os.makedirs(os.path.join(CONF_DIR, "run"), exist_ok=True)
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
        else:
            cfg = default_config(self.cat, gpus_snapshot())
            save_config(cfg)
            try:                                 # a new installation starts with "auto": nothing to change, no note
                with open(os.path.join(CONF_DIR, "kv-auto-migrated"), "w") as f:
                    f.write(time.ctime() + " (new installation)\n")
            except OSError:
                pass
            log("no config yet: wrote the recommended one to", CONFIG_PATH)
        cfg = migrate_kv_auto(cfg)
        self.apply(cfg, restart=False)
        for pf in glob.glob(os.path.join(CONF_DIR, "run", "*.pid")):
            Deployment.reap_stale(pf)
            os.unlink(pf)
        if os.environ.get("PE_AUTOSTART", "1") == "1":
            for d in self.config["deployments"]:
                if d.get("enabled", True):
                    self.request_start(d["id"], manual=False)

    def apply(self, cfg, restart):
        """Install a validated config. Changed deployments are only marked; restart=True restarts them now."""
        with self.lock:
            old, self.config = self.config, cfg
            _, rest = cpu_plan()
            if rest:
                try:
                    os.sched_setaffinity(0, [int(c) for c in rest.split(",")])   # this process: off the engines' main cores
                except OSError as e:
                    log("cpu pinning of the control plane failed:", e)
            new_ids = {d["id"] for d in cfg["deployments"]}
            changed = []
            for did in list(self.deps):
                if did not in new_ids:
                    dep = self.deps.pop(did)
                    threading.Thread(target=dep.stop, daemon=True).start()
            for spec in cfg["deployments"]:
                dep = self.deps.get(spec["id"])
                if dep is None:
                    self.deps[spec["id"]] = Deployment(spec, next(self.ports))
                    if self.config is not None and spec.get("enabled", True) and old is not None:
                        changed.append(spec["id"])      # new deployment: "restart" starts it
                    continue
                running = dep.proc is not None and dep.proc.poll() is None
                if dep.spec != spec:
                    if running:
                        dep.pending_spec = spec
                        changed.append(dep.id)
                    else:
                        dep.spec, dep.pending_spec = spec, None
                        if spec.get("enabled", True):
                            changed.append(dep.id)       # not running: "restart" starts it
                elif dep.pending_spec is not None:
                    dep.pending_spec = None              # changed back to what runs
            for did in changed if restart else []:
                self.request_restart(did)
            return changed

    def request_start(self, did, manual=True, gen=None):
        """gen: the stop generation the start belongs to (a restart passes the one from before its own stop); default: now."""
        with self.lock:
            dep = self.deps.get(did)
            if dep is not None:
                g = dep.stop_gen if gen is None else gen
                if did in self.start_queue and did in self.req_gen:
                    g = max(g, self.req_gen[did])   # two restarts in a row: the later generation counts, whichever finishes last
                self.req_gen[did] = g
            if manual:
                self.manual.add(did)
            if did not in self.start_queue:
                self.start_queue.append(did)
        self.wake.set()

    def request_restart(self, did, manual=True):
        dep = self.deps[did]
        g0 = dep.stop_gen                        # a stop pressed from now on (even during the RAM check) cancels this restart
        threading.Thread(target=self._restart, args=(dep, manual, g0), daemon=True).start()

    def _restart(self, dep, manual=True, g0=None):
        g0 = dep.stop_gen if g0 is None else g0
        new = dep.pending_spec or dep.spec
        if dep.proc and dep.proc.poll() is None and new.get("enabled", True):
            r = ram_plan(new, load_catalog(), exclude=dep.id, restart=True)   # check BEFORE stopping, with its own memory counted back
            if r["verdict"] == "refused":
                dep.last_error = "restart refused, the running engine goes on: " + r["message"].removeprefix("not started: ")
                log(f"{dep.id}: {dep.last_error}")
                return
        with dep.lock:
            if dep.stop_gen != g0:
                return                           # stop was pressed after the restart was asked for: stop wins
            dep.stop_gen += 1                    # invalidates older queued starts; a stop pressed from here on raises it again
            gen = dep.stop_gen
        dep.stop()
        if dep.pending_spec:
            dep.spec, dep.pending_spec = dep.pending_spec, None
        if dep.spec.get("enabled", True):
            self.request_start(dep.id, manual, gen=gen)

    def stop(self, did):
        dep = self.deps[did]
        with self.lock:
            if did in self.start_queue:
                self.start_queue.remove(did)
            self.manual.discard(did)
        with dep.lock:                           # a start check running now finishes first; then it is undone: stop always wins
            dep.stop_gen += 1
            dep.ram_wait = None
        dep.stop()
        with dep.lock:
            dep.ram_wait = None
        if getattr(dep, "pending_spec", None):
            dep.spec, dep.pending_spec = dep.pending_spec, None

    def run(self):
        """Health polls; starts queued deployments one at a time (each waits until the previous one is ready)."""
        while True:
            for dep in list(self.deps.values()):
                dep.poll()
                self.retry_tick(dep)
            starting = any(d.state == "starting" for d in self.deps.values())
            if not starting and self.start_queue:
                with self.lock:
                    did = self.start_queue.popleft() if self.start_queue else None
                    # deployments with "helpers" start last: the others first (one at a time, each until ready), so that their cards can be judged
                    d0 = self.deps.get(did)
                    if d0 and d0.spec.get("helpers") and any(not (self.deps.get(x) and self.deps[x].spec.get("helpers")) for x in self.start_queue):
                        self.start_queue.append(did)
                        did = None
                dep = self.deps.get(did)
                if dep:
                    # a card still held by another (stopping) deployment: wait
                    busy = {g for d in self.deps.values() if d is not dep and d.proc and d.proc.poll() is None for g in d.spec["gpus"]}
                    if busy.intersection(dep.spec["gpus"]):
                        dep.last_error = f"waiting: GPU {sorted(busy.intersection(dep.spec['gpus']))} still in use by another deployment"
                        with self.lock:
                            self.start_queue.append(did)
                    else:
                        self.cat = load_catalog()
                        with self.lock:
                            manual = did in self.manual
                            self.manual.discard(did)
                            gen = self.req_gen.pop(did, None)
                        dep.start(self.cat, manual=manual, gen=gen)
            self.wake.wait(1.0)
            self.wake.clear()

    def retry_tick(self, dep):
        """A deployment waiting for RAM: try again when its time has come; disabled meanwhile: no more tries."""
        with dep.lock:
            if dep.ram_wait and not dep.spec.get("enabled", True):
                dep.ram_wait = None
                if dep.state == "waiting":
                    dep.state, dep.last_error = "stopped", None
                return
            due = dep.ram_wait and time.time() >= dep.ram_wait[0]
        if due and dep.id not in self.start_queue:
            self.request_start(dep.id, manual=False)

    def shutdown(self):
        ts = [threading.Thread(target=d.stop, kwargs={"timeout": 20}) for d in self.deps.values()]
        for t in ts:
            t.start()
        for t in ts:
            t.join()

    def model_deps(self, model):
        """Deployments (any state) serving a model name or alias."""
        models = {m["id"]: m for m in self.cat["models"]}
        return [d for d in self.deps.values()
                if model == d.spec["model"] or model in models.get(d.spec["model"], {}).get("aliases", [])]

    def pick(self, model, wait_s=None):
        """-> (deployment, None) or (None, (http status, message, retry-after s)).
        A known model is only ever served by its own deployments: while they are (re)starting the request waits up to
        PE_WAIT_READY_S (default 90 s), then gets 503 + Retry-After. A name nobody serves: 404 (PE_UNKNOWN_MODEL=any: any
        ready deployment). No model given: the least loaded ready deployment."""
        wait_s = float(os.environ.get("PE_WAIT_READY_S", "90")) if wait_s is None else wait_s

        def load(d):
            slots = d.health.get("slots") or 1
            return (d.inflight / slots, d.health.get("pending_prefill_tokens") or 0)
        deadline = time.time() + wait_s
        while True:
            if model:
                cands = self.model_deps(model)
                if not cands:
                    if os.environ.get("PE_UNKNOWN_MODEL", "404") != "any":
                        names = sorted({a for d in self.deps.values() for m in self.cat["models"] if m["id"] == d.spec["model"] for a in m["aliases"]})
                        return None, (404, f"model {model!r} is not served here (models: {', '.join(names)})", None)
                    cands = list(self.deps.values())
            else:
                cands = list(self.deps.values())
            ready = [d for d in cands if d.state == "ready"]
            if ready:
                return min(ready, key=load), None
            coming = [d for d in cands if d.state in ("starting", "stopping") or d.pending_spec is not None or d.id in self.start_queue]
            if not coming:
                return None, (503, f"no engine for {model or 'this request'} is running (see /monitor)", 30)
            if time.time() >= deadline:
                return None, (503, f"the engine for {model or 'this request'} is starting, retry shortly", 15)
            time.sleep(0.25)


SUP = Supervisor()


# ---------------------------------------------------------------- request log
class Records:
    def __init__(self):
        self.lock = threading.Lock()
        self.items: collections.OrderedDict[str, dict] = collections.OrderedDict()

    def add(self, rec):
        with self.lock:
            self.items[rec["id"]] = rec
            while len(self.items) > MAX_RECORDS:
                self.items.popitem(last=False)

    def summaries(self):
        keys = ("id", "path", "model", "deployment", "state", "started_at", "wallclock_s", "queue_s", "first_token_s",
                "stream", "http_status", "usage", "timings", "response_format")
        with self.lock:
            return [{k: r.get(k) for k in keys} for r in reversed(self.items.values())]

    def get(self, rid):
        with self.lock:
            r = self.items.get(rid)
            return copy.deepcopy(r) if r else None


RECORDS = Records()


def clip(s):
    return s if len(s) <= CAPTURE_LIMIT else s[:CAPTURE_LIMIT]


class Capture:
    """Collects the answer text, reasoning, usage and timings from a response (JSON or SSE) in any of the API formats."""

    def __init__(self):
        self.out, self.reason = [], []
        self.n_out = self.n_reason = 0
        self.usage = self.timings = None
        self.buf = b""
        self.raw = []
        self.raw_n = 0

    def _add(self, lst, s, which):
        if not s:
            return
        n = self.n_out if which == "o" else self.n_reason
        if n < CAPTURE_LIMIT:
            lst.append(s)
        if which == "o":
            self.n_out += len(s)
        else:
            self.n_reason += len(s)

    def obj(self, j):
        if not isinstance(j, dict):
            return
        if isinstance(j.get("usage"), dict):
            self.usage = j["usage"]
        if isinstance(j.get("timings"), dict):
            self.timings = j["timings"]
        t = j.get("type")
        if t == "message_start" and isinstance(j.get("message"), dict):        # Anthropic stream
            if isinstance(j["message"].get("usage"), dict):
                self.usage = dict(j["message"]["usage"])
        elif t == "message_delta" and isinstance(j.get("usage"), dict):
            self.usage = {**(self.usage or {}), **j["usage"]}
        elif t == "content_block_delta":
            d = j.get("delta") or {}
            self._add(self.out, d.get("text") or d.get("partial_json"), "o")
            self._add(self.reason, d.get("thinking"), "r")
        elif t == "response.output_text.delta":                                # Responses stream
            self._add(self.out, j.get("delta"), "o")
        elif t in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
            self._add(self.reason, j.get("delta"), "r")
        elif t == "response.completed" and isinstance(j.get("response"), dict):
            if isinstance(j["response"].get("usage"), dict):
                self.usage = j["response"]["usage"]
        for c in j.get("choices") or []:                                       # OpenAI chat / completions
            d = c.get("delta") or c.get("message") or {}
            if isinstance(d, dict):
                self._add(self.out, d.get("content") if isinstance(d.get("content"), str) else None, "o")
                self._add(self.reason, d.get("reasoning_content"), "r")
                for tc in d.get("tool_calls") or []:
                    f = tc.get("function") or {}
                    self._add(self.out, (f"\n[tool call {f.get('name')}] " if f.get("name") else "") + (f.get("arguments") or ""), "o")
            self._add(self.out, c.get("text"), "o")
        if "content" in j and isinstance(j["content"], str) and "choices" not in j:   # /completion
            self._add(self.out, j["content"], "o")
        if j.get("type") == "message" and isinstance(j.get("content"), list):          # Anthropic JSON
            for b in j["content"]:
                if b.get("type") == "text":
                    self._add(self.out, b.get("text"), "o")
                elif b.get("type") == "thinking":
                    self._add(self.reason, b.get("thinking"), "r")
                elif b.get("type") == "tool_use":
                    self._add(self.out, f"\n[tool call {b.get('name')}] {json.dumps(b.get('input'))}", "o")
        if j.get("object") == "response" and isinstance(j.get("output"), list):         # Responses JSON
            for item in j["output"]:
                for c in item.get("content") or []:
                    if c.get("type") == "output_text":
                        self._add(self.out, c.get("text"), "o")
                    elif c.get("type") == "reasoning_text":
                        self._add(self.reason, c.get("text"), "r")
                if item.get("type") == "function_call":
                    self._add(self.out, f"\n[tool call {item.get('name')}] {item.get('arguments')}", "o")

    def raw_add(self, data):
        if self.raw_n < CAPTURE_LIMIT:
            self.raw.append(data)
            self.raw_n += len(data)

    def sse(self, data):
        self.raw_add(data)
        self.buf += data
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            line = line.strip()
            if line.startswith(b"data:"):
                p = line[5:].strip()
                if p and p != b"[DONE]":
                    try:
                        self.obj(json.loads(p))
                    except ValueError:
                        pass

    def text(self):
        return "".join(self.out), "".join(self.reason)


# ---------------------------------------------------------------- HTTP front end
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".svg": "image/svg+xml", ".woff2": "font/woff2", ".json": "application/json", ".png": "image/png"}
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization", "proxy-authenticate",
       "content-length", "host", "authorization", "x-api-key"}


class ClientGone(Exception):
    """The client closed its connection (as opposed to the engine failing)."""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "tenseries/" + VERSION

    def log_message(self, fmt, *args):
        if os.environ.get("PE_ACCESS_LOG") == "1":
            log(self.address_string(), fmt % args)

    # -- helpers
    def send(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, msg, typ="invalid_request_error"):
        self.send(code, {"error": {"code": code, "message": msg, "type": typ}})

    def authed(self):
        k = self.headers.get("x-api-key", "")
        a = self.headers.get("Authorization", "")
        if not k and a.startswith("Bearer "):
            k = a[7:].strip()
        if k and secrets.compare_digest(k.encode(), API_KEY.encode()):
            return True
        self.error(401, "Invalid API Key", "authentication_error")
        return False

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def static(self, path):
        name = os.path.basename(path)
        f = os.path.join(WEB, name)
        if not os.path.isfile(f):
            return self.error(404, "not found")
        with open(f, "rb") as fh:
            data = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(os.path.splitext(name)[1], "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- GET
    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path in ("/", "/monitor", "/monitor/"):
            return self.static("/monitor.html")
        if path.startswith("/web/"):
            return self.static(path)
        if path in ("/health", "/v1/health"):
            deps = [{"id": d.id, "state": d.state, "active": d.inflight} for d in SUP.deps.values()]   # active: requests in flight on this deployment (a numbers-only field, e.g. for sharing a card while another model is idle)
            ok = any(d["state"] == "ready" for d in deps)
            active = sum(d.inflight for d in SUP.deps.values())
            return self.send(200 if ok else 503, {"status": "ok" if ok else "unavailable", "deployments": deps,
                                                  "active_requests": active,
                                                  "idle_seconds": 0.0 if active else round(time.time() - LAST_ACTIVITY[0], 1)})
        if not self.authed():
            return
        if path in ("/v1/models", "/models"):
            data, seen = [], set()
            for d in SUP.deps.values():
                if d.state != "ready":
                    continue
                m = next((x for x in SUP.cat["models"] if x["id"] == d.spec["model"]), None)
                for name in (m["aliases"] if m else [d.spec["model"]]):
                    if name not in seen:
                        seen.add(name)
                        data.append({"id": name, "object": "model", "created": int(STARTED), "owned_by": "tenseries",
                                     "meta": {"deployment": d.id, "slots": d.health.get("slots"), "n_ctx_slot": d.health.get("n_ctx_slot")}})
            return self.send(200, {"object": "list", "data": data})
        if path == "/v1/status":
            return self.send(200, status())
        if path == "/api/requests":
            q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
            if "id" in q:
                from urllib.parse import unquote
                r = RECORDS.get(unquote(q["id"]))
                return self.send(200, r) if r else self.error(404, "unknown request id")
            return self.send(200, {"requests": RECORDS.summaries()})
        if path == "/api/settings":
            SUP.cat = load_catalog()
            g = gpus_snapshot()
            return self.send(200, {"config": SUP.config, "catalog": SUP.cat, "recommendations": recommendations(SUP.cat, g), "gpus": g,
                                   "pending_restart": [d.id for d in SUP.deps.values() if getattr(d, "pending_spec", None)]})
        if path in ("/props", "/slots"):
            return self.proxy(b"", "GET")
        return self.error(404, f"unknown endpoint {path}")

    # -- POST
    def do_POST(self):
        path = self.path.partition("?")[0]
        if not self.authed():
            self.body()
            return
        if path == "/api/settings":
            try:
                cfg = json.loads(self.body() or b"{}")
            except ValueError:
                return self.error(400, "invalid JSON")
            SUP.cat = load_catalog()
            cfg = {"deployments": cfg.get("deployments")}
            for d in cfg["deployments"] if isinstance(cfg["deployments"], list) else []:
                if isinstance(d, dict) and isinstance(d.get("options"), dict):   # typed JSON from the page -> env strings
                    d["options"] = {k: ("1" if v is True else "0" if v is False else "" if v is None else
                                        (str(int(v)) if isinstance(v, float) and v.is_integer() and k != "PE_DECODE_SHARE" else str(v)))
                                    for k, v in d["options"].items()}
            errors = validate(cfg, SUP.cat, gpus_snapshot())
            if errors:
                return self.send(400, {"ok": False, "errors": errors, "restart": []})
            save_config(cfg)
            changed = SUP.apply(cfg, restart=bool(json.loads(self.headers.get("X-Apply", "false"))))
            log("settings saved; needs restart:", changed)
            return self.send(200, {"ok": True, "errors": [], "restart": changed})
        if path == "/api/ramplan":
            # settings page, before saving: worst case and verdict of each deployment in the draft. A running one is judged as if
            # restarted (its own memory counted back); one that does not run books its worst case for the ones after it (as if all start).
            try:
                draft = json.loads(self.body() or b"{}")
                draft = draft.get("deployments") if isinstance(draft, dict) else None
                if not isinstance(draft, list) or not all(isinstance(d, dict) for d in draft):
                    return self.error(400, "deployments must be a list of objects")
                for d in draft:
                    if not isinstance(d.get("options", {}), dict):
                        return self.error(400, "options must be an object")
                    d["options"] = {str(k): ("" if v is None else "1" if v is True else "0" if v is False else str(v)) for k, v in (d.get("options") or {}).items()}
                SUP.cat = load_catalog()
                errors = validate({"deployments": draft}, SUP.cat, gpus_snapshot())
                if errors:
                    return self.send(400, {"ok": False, "errors": errors})
                out = plan_draft(draft)
                return self.send(200, {"plans": out, "reserve_gb": reserve_gb(), "host": mem_info()})
            except Exception as ex:   # noqa: BLE001 - bad input must never end the control program
                return self.error(400, f"cannot check this draft ({type(ex).__name__})")
        if path.startswith("/api/deployments/"):
            self.body()
            parts = path.split("/")
            if len(parts) != 5 or parts[3] not in SUP.deps or parts[4] not in ("start", "stop", "restart"):
                return self.error(404, "unknown deployment or action")
            did, act = parts[3], parts[4]
            if act == "start":
                dep = SUP.deps[did]
                if not (dep.proc and dep.proc.poll() is None):
                    r = ram_plan(dep.spec, SUP.cat, exclude=did)
                    if r["verdict"] == "refused":     # a person asked: refuse at once, with the numbers
                        with dep.lock:
                            if dep.ram_wait:             # it was waiting for RAM already: the automatic retry goes on
                                msg = r["message"] + f"; still trying again by itself every {RAM_RETRY_S} s"
                                dep.state, dep.last_error, dep.ram_wait = "waiting", msg, (time.time() + RAM_RETRY_S, msg)
                            else:
                                msg = r["message"]
                                dep.state, dep.last_error = "error", msg
                        log(f"{did}: {msg}")
                        return self.send(409, {"ok": False, "error": msg, "ram": r})
                SUP.request_start(did)
            elif act == "stop":
                threading.Thread(target=SUP.stop, args=(did,), daemon=True).start()
            else:
                SUP.request_restart(did)
            log(f"{did}: {act} requested from the monitor")
            return self.send(200, {"ok": True})
        if path in PROXY_POST:
            return self.proxy(self.body(), "POST")
        self.body()
        return self.error(404, f"unknown endpoint {path}")

    def _cw(self, data):
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError as e:
            raise ClientGone() from e

    def _eh(self):
        try:
            self.end_headers()
        except OSError as e:
            raise ClientGone() from e

    # -- proxy
    def _watch_client(self, engine_sock, gone, done):
        """Nothing is sent while a prompt is read, so a client that leaves is only seen by watching its connection.
        Then the engine's connection is shut down and the engine drops the request."""
        # poll(), not select(): select() fails for file numbers >= 1024. A client that only closes its sending side counts as gone (rare for HTTP).
        try:
            pl = select.poll(); pl.register(self.connection, select.POLLIN | select.POLLHUP | select.POLLERR)
        except (OSError, ValueError):
            return
        while not done.wait(0.5):
            try:
                ev = pl.poll(0)
                if not ev or (not (ev[0][1] & (select.POLLHUP | select.POLLERR)) and self.connection.recv(1, socket.MSG_PEEK)):
                    continue
            except OSError:
                pass
            if done.is_set():
                return
            gone.set()
            try:
                engine_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            return

    def proxy(self, raw, method):
        path = self.path
        model, stream, req = None, False, None
        if raw:
            try:
                req = json.loads(raw)
                model = req.get("model") if isinstance(req, dict) else None
                stream = bool(req.get("stream")) if isinstance(req, dict) else False
            except ValueError:
                pass
        p0 = path.partition("?")[0]
        if model is None and "?" in path:                  # GET /props?model=qwen4 picks that model's engine
            from urllib.parse import parse_qs
            model = (parse_qs(path.partition("?")[2]).get("model") or [None])[0]
        t0 = time.time()
        dep, perr = SUP.pick(model, wait_s=None if p0 in GENERATING or p0 in PROXY_POST else 0)
        rec = None
        if p0 in GENERATING:
            fmt = "text"
            if isinstance(req, dict) and isinstance(req.get("response_format"), dict):
                fmt = req["response_format"].get("type", "text")
            rec = {"id": "req-" + uuid.uuid4().hex[:12], "path": p0, "model": model, "deployment": dep.id if dep else None,
                   "state": "queued", "started_at": time.time(), "wallclock_s": None, "queue_s": None, "first_token_s": None,
                   "stream": stream, "http_status": None, "usage": None, "timings": None, "response_format": fmt,
                   "input": clip(json.dumps(req, indent=2, ensure_ascii=False) if req is not None else raw.decode("utf-8", "replace")),
                   "output": "", "reasoning": "", "response": "", "error": None}
            RECORDS.add(rec)
        if not dep:
            code, msg, retry = perr
            if rec:
                rec.update(state="error", http_status=code, wallclock_s=round(time.time() - t0, 3), error={"message": msg})
            body = {"error": {"code": code, "message": msg, "type": "not_found_error" if code == 404 else "unavailable_error"}}
            return self.send(code, body, {"Retry-After": str(retry)} if retry else None)
        dep.inflight += 1
        if p0 in GENERATING:
            LAST_ACTIVITY[0] = time.time()
        cap = Capture()
        sent_headers, is_sse_resp = [False], [False]
        conn = None
        gone, done = threading.Event(), threading.Event()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", dep.port, timeout=3600)
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            hdr["Authorization"] = f"Bearer {dep.key}"
            if raw:
                hdr["Content-Length"] = str(len(raw))
            conn.request(method, path, body=raw if raw else None, headers=hdr)
            if p0 in GENERATING:
                threading.Thread(target=self._watch_client, args=(conn.sock, gone, done), daemon=True).start()
            resp = conn.getresponse()
            if rec:
                rec.update(state="generating", http_status=resp.status, queue_s=round(time.time() - t0, 3))
            ctype = resp.getheader("Content-Type", "")
            is_sse = "text/event-stream" in ctype
            data = None if is_sse else resp.read()        # IncompleteRead / reset -> 503 below, nothing sent yet
            sent_headers[0], is_sse_resp[0] = True, is_sse
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            if is_sse:
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "keep-alive")
                self._eh()
                first = True
                while True:
                    data = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
                    if not data:
                        break
                    if first and rec:
                        rec["first_token_s"] = round(time.time() - t0, 3)
                        first = False
                    self._cw(b"%x\r\n%s\r\n" % (len(data), data))
                    if rec:
                        cap.sse(data)
                self._cw(b"0\r\n\r\n")
            else:
                self.send_header("Content-Length", str(len(data)))
                self._eh()
                self._cw(data)
                if rec:
                    rec["first_token_s"] = round(time.time() - t0, 3)
                    cap.raw_add(data)
                    try:
                        cap.obj(json.loads(data))
                    except ValueError:
                        pass
            if rec:
                out, reason = cap.text()
                body = b"".join(cap.raw).decode("utf-8", "replace")
                err = None
                if resp.status >= 400:
                    try:
                        err = json.loads(body).get("error")
                    except (ValueError, AttributeError):
                        err = {"message": body[:2000]}
                    if not isinstance(err, dict):
                        err = {"message": str(err)}
                rec.update(state="error" if resp.status >= 400 else "completed", output=out, reasoning=reason,
                           response="" if is_sse else body, usage=cap.usage, timings=cap.timings, error=err,
                           wallclock_s=round(time.time() - t0, 3), output_truncated=cap.n_out > CAPTURE_LIMIT)
        except (ClientGone, OSError, http.client.HTTPException) as e:
            self.close_connection = True
            if gone.is_set() or isinstance(e, ClientGone):
                if rec:
                    out, reason = cap.text()
                    rec.update(state="disconnected", output=out, reasoning=reason, wallclock_s=round(time.time() - t0, 3),
                               error={"message": "client disconnected"})
                return
            restarting = dep.state != "ready"
            code = 503 if restarting else 502
            msg = f"engine {dep.id} {'restarted' if restarting else 'failed'} during the request ({type(e).__name__}); retry"
            if rec:
                rec.update(state="error", http_status=code, wallclock_s=round(time.time() - t0, 3), error={"message": msg})
            if sent_headers[0] and is_sse_resp[0]:        # stream cut: tell the client in-band, end the chunked body
                try:
                    ev = b"data: " + json.dumps({"error": {"code": code, "message": msg, "type": "unavailable_error"}}).encode() + b"\n\n"
                    self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(ev), ev))
                    self.wfile.flush()
                except OSError:
                    pass
            if not sent_headers[0]:
                try:
                    self.send(code, {"error": {"code": code, "message": msg, "type": "unavailable_error" if restarting else "server_error"}},
                              {"Retry-After": "15"} if restarting else None)
                except OSError:
                    pass
        finally:
            done.set()
            dep.inflight -= 1
            if p0 in GENERATING:
                LAST_ACTIVITY[0] = time.time()
            if conn:
                conn.close()


def status():
    deps = [d.describe(SUP.cat) for d in SUP.deps.values()]
    g = gpus_snapshot()
    apps = apps_snapshot()
    own = {d.proc.pid for d in SUP.deps.values() if d.proc and d.proc.poll() is None}
    for x in g:
        x["assigned_to"] = next((d["id"] for d in deps if x["index"] in d["gpus"] and d["state"] in ("starting", "ready", "stopping")), None)
        x["foreign"] = foreign_use(x, apps, own, x["assigned_to"] is not None)
    return {"version": VERSION, "uptime_s": round(time.time() - STARTED), "activity": {"in_flight": sum(d.inflight for d in SUP.deps.values())},
            "deployments": deps, "gpus": g, "host": mem_info(), "notices": notices(), "installed_idle": installed_idle(SUP.cat, list(SUP.deps.values())), "model": ", ".join(d["model_name"] for d in deps if d["state"] == "ready")}


def main():
    global _gpus, _apps
    _gpus = query_gpus() or []
    _apps = query_apps() or []
    threading.Thread(target=gpu_poller, daemon=True).start()
    SUP.load()
    threading.Thread(target=SUP.run, daemon=True).start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True

    def bye(*_):
        log("shutting down: stopping engines")
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, bye)
    signal.signal(signal.SIGINT, bye)
    log(f"tenseries {VERSION} on {HOST}:{PORT}; monitor: http://<host>:{PORT}/monitor; config {CONFIG_PATH}")
    try:
        srv.serve_forever()
    finally:
        SUP.shutdown()


if __name__ == "__main__":
    main()
