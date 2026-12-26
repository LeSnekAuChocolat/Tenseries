#!/bin/bash
# SPDX-License-Identifier: MPL-2.0
# Packs a release into dist/: the archive, its checksum and the installer. Run ./build.sh first.
# Upload all three files to one GitHub release; the installer finds them through "releases/latest".
set -euo pipefail
U="$(cd "$(dirname "$0")/.." && pwd)"; T="${TOOLCHAIN:-$U/.toolchain}"; D="$U/dist"; N=tenseries-linux-x86_64
rm -rf "$D"; mkdir -p "$D/$N/bin" "$D/$N/lib" "$D/$N/control"; cd "$U"
for b in pe-muse-sm61 pe-muse-sm60 pe-muse-tp pe-qwen4-sm61 pe-cascade-sm61 pe-nemo-sm61; do [ -x bin/$b ] || { echo "bin/$b is missing, run ./build.sh"; exit 1; }; strip -o "$D/$N/bin/$b" bin/$b; done
# file names from the compiler must not reveal who built it: build in a neutral folder such as /tmp/tenseries-build
if grep -lE "$HOME|/home/[a-z]" "$D/$N"/bin/*; then echo "these programs contain a path of a home folder; build in a neutral folder"; exit 1; fi
if [ -d common/ffsafe ]; then cp -r common/ffsafe "$D/$N/bin/"; chmod 755 "$D/$N"/bin/ffsafe/*; fi       # the server calls ffmpeg only through these two scripts
for l in libcublas.so.12 libcublasLt.so.12; do cp -L "$T/cuda/lib/$l" "$D/$N/lib/$l"; done       # unmodified, as the CUDA EULA asks
cp -r control/*.py control/*.json control/web "$D/$N/control/"
cp -r tenseries VERSION README.md LICENSE THIRD_PARTY.md docs "$D/$N/"
if [ -n "${HEADS:-}" ]; then mkdir -p "$D/$N/heads"; cp -r "$HEADS"/. "$D/$N/heads/"; chmod -R u=rwX,go=rX "$D/$N/heads"; fi       # HEADS=folder with qwen4-35b-a3b/{head.safetensors,successors.bin,fallback.bin}; not part of the source
mkdir "$D/$N/licenses"; cp "$T/cuda/LICENSE" "$D/$N/licenses/NVIDIA-CUDA-EULA.txt"; cp "$T/llama.cpp/LICENSE" "$D/$N/licenses/llama.cpp.txt"
(cd "$T/llama.cpp" && find licenses vendor -type f -iname 'licen[sc]e*') | while read -r v; do     # vendor/hash/xxhash/LICENSE -> xxhash-LICENSE.txt
  case "$v" in licenses/*) n="$(basename "$v")" ;; *) n="$(basename "$(dirname "$v")")-LICENSE" ;; esac; cp "$T/llama.cpp/$v" "$D/$N/licenses/$n.txt"; done
tar -C "$D" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@${SOURCE_DATE_EPOCH:-$(git log -1 --format=%ct 2>/dev/null || date +%s)}" -cf - "$N" | xz -T0 -6 > "$D/$N.tar.xz"
rm -rf "${D:?}/$N"; cp install.sh "$D/"; (cd "$D" && sha256sum "$N.tar.xz" > "$N.tar.xz.sha256"); ls -la "$D"
