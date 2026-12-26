#!/bin/bash
# SPDX-License-Identifier: MPL-2.0
# Builds the engines into bin/.   ./build.sh [muse_sm61] [muse_sm60] [muse_tp] [qwen4_sm61] [cascade_sm61] [nemo_sm61]     (default: all)
# Uses the tools fetched by scripts/toolchain.sh (run automatically; nothing is installed on the system, no root needed).
# env: TOOLCHAIN=folder (default .toolchain)   JOBS=number of parallel jobs (default: all cores, at most one per 2 GB of memory)
set -euo pipefail
U="$(cd "$(dirname "$0")" && pwd)"; T="${TOOLCHAIN:-$U/.toolchain}"
command -v cmake >/dev/null || { echo "missing program: cmake (install the packages cmake and make)"; exit 1; }
"$U/scripts/toolchain.sh" "$T"; T="$(cd "$T" && pwd)"
MEM=$(awk '/MemAvailable/{print int($2/2097152)}' /proc/meminfo); J=${JOBS:-$(( MEM < $(nproc) ? (MEM > 0 ? MEM : 1) : $(nproc) ))}
CXX="$T/sysroot/wrap/g++"; CC="$T/sysroot/wrap/gcc"; NVCC="$T/cuda/bin/nvcc"; L="$T/llama.cpp"; B="$T/llama-build"
mkdir -p "$U/bin" "$U/obj"

# llama.cpp as static libraries: tokenizer, chat templates, sampling, image encoder. AVX is the only CPU requirement.
build_llama() {
  [ ! -f "$B/.done" ] || return 0
  echo "building llama.cpp ($J jobs) ..."
  cmake -S "$L" -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCUDAToolkit_ROOT="$T/cuda" -DCMAKE_CUDA_ARCHITECTURES="60;61" \
    -DCMAKE_CUDA_FLAGS="-Wno-deprecated-gpu-targets" -DGGML_CUDA_NCCL=OFF -DGGML_CCACHE=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF \
    -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF > "$U/obj/llama.log" 2>&1 \
  && cmake --build "$B" -j "$J" --target server-context mtmd llama-common >> "$U/obj/llama.log" 2>&1 \
  || { grep -nE 'error|Error' "$U/obj/llama.log" | head; echo "llama.cpp: build failed, see obj/llama.log"; exit 1; }
  touch "$B/.done"; }

# llama.cpp's processor part once more with AVX2, only for NemoChonk: the processor computes a share of that model
build_cpu2() {
  [ ! -f "$B-avx2/.done" ] || return 0
  cmake -S "$L" -B "$B-avx2" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
    -DGGML_CUDA=OFF -DGGML_CCACHE=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
    -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF > "$U/obj/cpu2.log" 2>&1 \
  && cmake --build "$B-avx2" -j "$J" --target ggml-cpu >> "$U/obj/cpu2.log" 2>&1 \
  || { grep -nE 'error|Error' "$U/obj/cpu2.log" | head; echo "llama.cpp (AVX2): build failed, see obj/cpu2.log"; exit 1; }
  touch "$B-avx2/.done"; }


INC="-I$L/ggml/include -I$L/ggml/src"
SINC="-I$L/include -I$L/ggml/include -I$L/common -I$L/vendor -I$L/tools/server -I$L/tools/mtmd"

compile() {   # NAME SM KERNEL_SOURCE SERVER_SOURCE COMMON_KERNELS DEFINES [SECOND_SM: the common kernels also for these cards]
  local O="$U/obj/$1" nv="$NVCC -ccbin $CXX -O3 -std=c++17 -gencode arch=compute_$2,code=sm_$2 -Wno-deprecated-gpu-targets $6 $INC" p=() ok=1
  mkdir -p "$O"
  if [ -f "$O/.done" ] && [ -z "$(find "$U/common" "$U/backends/$1" "$U/build.sh" -newer "$O/.done" -type f | head -1)" ]; then return 0; fi     # nothing changed
  rm -f "$O/.done"; touch "$O/.start"; echo "building $1 ..."
  $nv -c "$U/$3" -o "$O/engine.o" > "$O/engine.log" 2>&1 & p+=($!)
  "$CXX" -O2 -std=c++17 $SINC -c "$U/$4" -o "$O/server.o" > "$O/server.log" 2>&1 & p+=($!)
  for k in $5; do $nv ${7:+-gencode arch=compute_$7,code=sm_$7} -c "$U/common/$k.cu" -o "$O/$k.o" > "$O/$k.log" 2>&1 & p+=($!); done
  for x in "${p[@]}"; do wait "$x" || ok=0; done
  [ $ok = 1 ] || { grep -hE 'error' "$O"/*.log | head; echo "$1: build failed, see obj/$1/"; return 1; }
  mv "$O/.start" "$O/.done"; }

link() {   # NAME COMMON_KERNELS OUTPUT
  local O="$U/obj/$1" objs lib=""; objs="$O/server.o $O/engine.o"; for k in $2; do objs="$objs $O/$k.o"; done
  for a in server-context mtmd llama-common llama-common-base llama ggml ggml-cuda ggml-cpu ggml-base cpp-httplib vendor-hash vendor-wuffs; do local from="$B"; [ "$1.$a" != nemo_sm61.ggml-cpu ] || from="$B-avx2"; lib="$lib $(find "$from" -name "lib$a.a" | head -1)"; done
  # cudart, libstdc++ and libgcc are linked in; cublas is loaded from ../lib
  "$NVCC" -ccbin "$CXX" -o "$U/bin/$3" $objs -Xlinker --start-group $lib -Xlinker --end-group -L"$T/stub" -L"$T/cuda/lib" -lcublas -lcublasLt -lcuda -lpthread -ldl -lrt \
    -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc -Xlinker --as-needed -Xlinker -rpath -Xlinker '$ORIGIN/../lib' -Xlinker -rpath-link -Xlinker "$T/cuda/lib"
  echo "built bin/$3"; }

mkdir -p "$T/stub"; S="$(find "$T/cuda" -path '*stubs*' -name 'libcuda.so' | head -1)"; [ -n "$S" ] && cp -fL "$S" "$T/stub/libcuda.so"
# the build tree finds cublas through lib/ too
mkdir -p "$U/lib"; for f in "$T"/cuda/lib/libcublas.so.12 "$T"/cuda/lib/libcublasLt.so.12; do [ -e "$U/lib/$(basename "$f")" ] || ln -s "$f" "$U/lib/"; done
engine() {   # STEP NAME
  local K="ops prefill qmat"
  case "$2" in
  muse_sm61)  set -- "$1" muse_sm61 61 backends/muse_sm61/m6k.cu common/server.cpp "$K" -DPE_NO_MAIN pe-muse-sm61 ;;
  muse_sm60)  set -- "$1" muse_sm60 60 backends/muse_sm60/m1.cu common/server.cpp "$K" -DPE_NO_MAIN pe-muse-sm60 ;;
  muse_tp)    set -- "$1" muse_tp 60 backends/muse_tp/tp.cu common/server.cpp "$K" -DPE_NO_MAIN pe-muse-tp ;;
  qwen4_sm61) set -- "$1" qwen4_sm61 61 backends/qwen4_sm61/engine_qwen4.cu backends/qwen4_sm61/server.cpp "" "" pe-qwen4-sm61 ;;
  # Cascade: a P100-class card may help with long prompts, so its common kernels are built for both kinds of cards
  cascade_sm61) set -- "$1" cascade_sm61 61 backends/cascade_sm61/engine_cascade.cu backends/cascade_sm61/server.cpp "$K" "" pe-cascade-sm61 ;;
  nemo_sm61) set -- "$1" nemo_sm61 61 backends/nemo_sm61/engine_nemo.cu backends/nemo_sm61/server.cpp "" "-Xcompiler -mavx2 -Xcompiler -mfma -Xcompiler -mf16c -Xcompiler -mbmi2" pe-nemo-sm61 ;;
  *) echo "unknown engine: $2"; return 1 ;; esac
  if [ "$1" = compile ]; then local two=""; [ "$2" != cascade_sm61 ] || two=60; compile "${@:2:6}" "$two"; else link "$2" "$6" "$8"; fi; }

[ $# -gt 0 ] || set -- muse_sm61 muse_sm60 muse_tp qwen4_sm61 cascade_sm61 nemo_sm61
{ build_llama; case " $* " in *" nemo_sm61 "*) build_cpu2 ;; esac; } & W=$!
R=0; for b in "$@"; do engine compile "$b" || R=1; done
wait $W || R=1; [ $R = 0 ] || exit 1
for b in "$@"; do engine link "$b"; done
if [ -d "$U/common/ffsafe" ]; then rm -rf "$U/bin/ffsafe"; cp -r "$U/common/ffsafe" "$U/bin/"; chmod 755 "$U"/bin/ffsafe/*; fi      # video: ffmpeg is called only through these scripts
