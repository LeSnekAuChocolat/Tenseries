#!/bin/bash
# SPDX-License-Identifier: MPL-2.0
# Fetches everything needed to build tenseries into one folder, without root and without touching the system:
#   - the CUDA 12.8 compiler and libraries, as single archives from NVIDIA (by downloading them you accept the CUDA EULA:
#     https://docs.nvidia.com/cuda/eula/)
#   - the C++ compiler and C library of Ubuntu 22.04, so that the programs also run on older systems (glibc 2.35 or newer)
#   - the pinned llama.cpp source
# Usage: scripts/toolchain.sh [FOLDER]     (default: .toolchain next to build.sh; about 6 GB)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"; T="${1:-$HERE/.toolchain}"; mkdir -p "$T/dl"; T="$(cd "$T" && pwd)"
LLAMA_TAG=b13604; LLAMA_COMMIT=eab7ba7ffcc21ecc0ec05004cf14c7ebdfc3cb2d
CUDA_JSON=redistrib_12.8.1.json; CUDA_URL=https://developer.download.nvidia.com/compute/cuda/redist
UBU=https://archive.ubuntu.com/ubuntu
for p in curl python3 tar xz git ar zstd; do command -v $p >/dev/null || { echo "missing program: $p (install the packages curl python3 tar xz-utils git binutils zstd)"; exit 1; }; done
get() {   # URL SHA256 FILE
  if [ -f "$3" ] && echo "$2  $3" | sha256sum -c --quiet 2>/dev/null; then return; fi
  curl -fsSL --retry 5 -C - -o "$3" "$1" || { rm -f "$3"; curl -fsSL --retry 5 -o "$3" "$1"; }
  echo "$2  $3" | sha256sum -c --quiet || { rm -f "$3"; echo "checksum mismatch: $1"; exit 1; }; }

if [ ! -f "$T/cuda/.done" ]; then
  echo "CUDA 12.8 parts ..."; rm -rf "$T/cuda"; mkdir -p "$T/cuda"
  curl -fsSL -o "$T/dl/$CUDA_JSON" "$CUDA_URL/$CUDA_JSON"
  python3 -I - "$T/dl/$CUDA_JSON" > "$T/dl/cuda.list" <<'PY'
import json, sys
j = json.load(open(sys.argv[1]))
for c in ("cuda_nvcc", "cuda_cudart", "libcublas", "cuda_nvml_dev", "cuda_nvtx", "cuda_profiler_api", "cuda_cccl"):
    x = j[c]["linux-x86_64"]; print(x["relative_path"], x["sha256"])
PY
  p=(); while read -r rel sum; do f="$T/dl/$(basename "$rel")"; echo "  $(basename "$rel")"
    { get "$CUDA_URL/$rel" "$sum" "$f" && tar -xf "$f" -C "$T/cuda" --strip-components=1; } & p+=($!); done < "$T/dl/cuda.list"
  for x in "${p[@]}"; do wait "$x" || { echo "a download failed, run this script again"; exit 1; }; done
  ln -sfn lib "$T/cuda/lib64"                                # where nvcc looks for its libraries
  touch "$T/cuda/.done"
fi

if [ ! -f "$T/sysroot/.done" ]; then
  echo "Ubuntu 22.04 compiler ..."; rm -rf "$T/sysroot"; mkdir -p "$T/sysroot" "$T/dl/deb"
  for s in jammy jammy-updates; do curl -fsSL "$UBU/dists/$s/main/binary-amd64/Packages.xz" | xz -d > "$T/dl/$s.pkgs"; done
  python3 -I - "$T/dl/jammy.pkgs" "$T/dl/jammy-updates.pkgs" > "$T/dl/deb.list" <<'PY'
import sys
want = """libc6 libc6-dev libc-dev-bin linux-libc-dev libcrypt1 libcrypt-dev libgcc-s1 libgcc-11-dev libstdc++6 libstdc++-11-dev libgomp1 libitm1
 libatomic1 gcc-11 g++-11 cpp-11 gcc-11-base libisl23 libmpc3 libmpfr6 libgmp10 libzstd1 zlib1g binutils-x86-64-linux-gnu binutils-common libbinutils libctf0 libctf-nobfd0""".split()
pk = {}
for f in sys.argv[1:]:                       # the updates come last and win
    for para in open(f, encoding="utf-8").read().split("\n\n"):
        d = dict(l.split(": ", 1) for l in para.splitlines() if ": " in l and not l.startswith(" "))
        if d.get("Package") in want: pk[d["Package"]] = (d["Filename"], d["SHA256"])
gone = [w for w in want if w not in pk]
if gone: sys.exit("not found: " + " ".join(gone))
for w in want: print(*pk[w])
PY
  p=(); while read -r rel sum; do { get "$UBU/$rel" "$sum" "$T/dl/deb/$(basename "$rel")"; } & p+=($!); [ $(( ${#p[@]} % 6 )) != 0 ] || wait "${p[@]: -6}"; done < "$T/dl/deb.list"
  for x in "${p[@]}"; do wait "$x" || { echo "a download failed, run this script again"; exit 1; }; done
  while read -r rel sum; do f="$T/dl/deb/$(basename "$rel")"
    m="$(ar t "$f" | grep '^data.tar')"
    case "$m" in *.zst) ar p "$f" "$m" | zstd -dqc ;; *.xz) ar p "$f" "$m" | xz -dc ;; *) ar p "$f" "$m" | gzip -dc ;; esac | tar -x -C "$T/sysroot"
  done < "$T/dl/deb.list"
  S="$T/sysroot"; for d in lib lib64; do                      # merged /usr, as on the real system
    if [ -d "$S/$d" ] && [ ! -L "$S/$d" ]; then mkdir -p "$S/usr/$d"; cp -a "$S/$d/." "$S/usr/$d/"; rm -rf "$S/$d"; fi; ln -sfn "usr/$d" "$S/$d"; done
  mkdir -p "$S/wrap"
  for p in gcc g++; do cat > "$S/wrap/$p" <<W
#!/bin/sh
S="$S"
LD_LIBRARY_PATH="\$S/host" exec "\$S/usr/bin/x86_64-linux-gnu-$p-11" --sysroot="\$S" -B"\$S/tools/" "\$@"
W
  chmod +x "$S/wrap/$p"; done
  mkdir -p "$S/tools"; for p in ld as ar ranlib nm; do ln -sf "$S/usr/bin/x86_64-linux-gnu-$p" "$S/tools/$p"; done
  ln -sf x86_64-linux-gnu-ld.bfd "$S/usr/bin/x86_64-linux-gnu-ld"
  mkdir -p "$S/host"; for l in libisl.so.23 libmpc.so.3 libmpfr.so.6 libgmp.so.10 libzstd.so.1 libz.so.1 libopcodes-2.38-system.so libbfd-2.38-system.so libctf.so.0 libctf-nobfd.so.0; do
    ln -sf "$S/usr/lib/x86_64-linux-gnu/$l" "$S/host/$l"; done
  echo 'int main(){return 0;}' > "$T/dl/t.cpp"; "$S/wrap/g++" -o "$T/dl/t" "$T/dl/t.cpp"; "$T/dl/t"
  touch "$S/.done"
fi

if [ ! -d "$T/llama.cpp/.git" ]; then echo "llama.cpp $LLAMA_TAG ..."; git -c advice.detachedHead=false clone -q --depth 1 --branch $LLAMA_TAG https://github.com/ggml-org/llama.cpp "$T/llama.cpp"; fi
[ "$(git -C "$T/llama.cpp" rev-parse HEAD)" = $LLAMA_COMMIT ] || { echo "llama.cpp is not the pinned version $LLAMA_TAG"; exit 1; }
echo "Toolchain ready: $T"
