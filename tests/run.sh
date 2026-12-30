#!/bin/bash
# SPDX-License-Identifier: MPL-2.0
# Installer, setup and server in a temporary folder, with stand-ins for the driver, the engines and the download server.
# Needs no card, downloads nothing, leaves no traces.   KEEP=1 keeps the folder.
# tests/run.sh runs all parts at the same time; tests/run.sh check|life|models|cards runs one.
set -euo pipefail
if [ $# = 0 ]; then
  L="$(mktemp -d)"; P=${PORT:-28640}; R=0; p=(); n=0
  for part in check life models cards; do PORT=$((P + 100 * n)) "$0" $part > "$L/$part" 2>&1 & p+=($!); n=$((n + 1)); done
  for x in "${p[@]}"; do wait "$x" || R=1; done
  cat "$L"/*; rm -rf "$L"; [ $R = 0 ] && echo "all tests passed" || echo "SOME TESTS FAILED"; exit $R
fi
PART=$1
U="$(cd "$(dirname "$0")/.." && pwd)"; W="$(mktemp -d)"; N=tenseries-linux-x86_64; PORT=${PORT:-28640}
export HOME="$W/home" PATH="$W/fake:$PATH"; unset XDG_CONFIG_HOME XDG_DATA_HOME PE_CONF_DIR TENSERIES_HOME TENSERIES_BIN
# no systemd user session in the test: it must never touch the real services of this user
export DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent XDG_RUNTIME_DIR="$W/none"
TS="$HOME/.local/bin/tenseries"; DP=
done_() { "$TS" stop >/dev/null 2>&1 || true; [ -n "$DP" ] && kill "$DP" 2>/dev/null || true; [ "${KEEP:-0}" = 1 ] && echo "kept: $W" || rm -rf "$W"; }
trap done_ EXIT
ok() { echo "ok    $1"; }; bad() { echo "FAIL  $1"; [ -f "$W/out" ] && tail -20 "$W/out"; exit 1; }
has() { grep -qF -- "$1" "$W/out" || bad "expected: $1"; }
ex() { set +e; "$@" > "$W/out" 2>&1 < /dev/null; RC=$?; set -e; }       # run, keep output and exit code
mkdir -p "$HOME" "$W/fake" "$W/$N/bin"; cp "$U/tests/fake/nvidia-smi" "$W/fake/"
cp -r "$U"/{tenseries,VERSION,control} "$W/$N/"; for b in pe-muse-sm61 pe-muse-sm60 pe-muse-tp pe-qwen4-sm61 pe-cascade-sm61 pe-nemo-sm61; do      # the wrapper lets the stand-in show up under its own name, like a real engine
  cp "$U/tests/fake/engine" "$W/$N/bin/$b.py"; printf '#!/bin/bash\nexec -a "$0" "$(command -v python3)" "$0.py" "$@"\n' > "$W/$N/bin/$b"; chmod +x "$W/$N/bin/$b"; done
mkdir "$W/$N/bin/ffsafe"; mkdir -p "$W/$N/heads/qwen4-35b-a3b"; echo x > "$W/$N/heads/qwen4-35b-a3b/head.safetensors"
# tiny model files, same names and folders as the real ones
python3 - "$W" "$N" <<'PY'
import hashlib, json, os, sys
w, n = sys.argv[1:]; p = f"{w}/{n}/control/downloads.json"; j = json.load(open(p))
for m in j["models"].values():
    for f in m["files"]:
        data = os.urandom(3_000_000); d = f"{w}/www/{f.get('repo', m['repo'])}/resolve/{f.get('revision', m['revision'])}/{f['file']}"
        os.makedirs(os.path.dirname(d), exist_ok=True); open(d, "wb").write(data); f["size"], f["sha256"] = len(data), hashlib.sha256(data).hexdigest()
json.dump(j, open(p, "w"))
PY
sed -i "s|https://huggingface.co/|http://127.0.0.1:$((PORT+50))/|" "$W/$N/tenseries"
python3 - "$W/www" $((PORT+50)) <<'PY' & DP=$!
import http.server, os, sys                  # download server: supports resume and cuts the first answer for every file
root, cut = sys.argv[1], set()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        d = open(root + self.path, "rb").read(); r = self.headers.get("Range"); a = int(r[6:-1]) if r else 0
        self.send_response(206 if r else 200); self.send_header("Content-Length", str(len(d) - a)); self.end_headers()
        if self.path not in cut: cut.add(self.path); self.wfile.write(d[a:a + 1_000_000]); self.close_connection = True; return
        self.wfile.write(d[a:])
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), H).serve_forever()
PY
tar -C "$W" -cJf "$W/$N.tar.xz" "$N"; (cd "$W" && sha256sum "$N.tar.xz" > "$N.tar.xz.sha256"); export TENSERIES_PACKAGE="$W/$N.tar.xz"

if [ $PART = check ]; then
echo 0000 > "$W/bad.tar.xz.sha256"; cp "$W/$N.tar.xz" "$W/bad.tar.xz"
TENSERIES_PACKAGE="$W/bad.tar.xz" ex sh "$U/install.sh" --no-setup; [ $RC != 0 ] || bad "a damaged archive was accepted"; has "damaged"; [ ! -e "$TS" ] || bad "command exists"; ok "damaged archive refused"; fi
if [ $PART != cards ]; then ex sh "$U/install.sh" --no-setup; [ $RC = 0 ] || bad install; has "is installed"; ok "install"; fi
if [ $PART = check ]; then
ex sh "$U/install.sh" --no-setup; [ $RC = 0 ] || bad reinstall; ok "install again"

FAKE_GPUS="Tesla P40|6.1|24576|5" ex "$TS" check; if command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null; then ! grep -q "package ffmpeg" "$W/out" || bad "hint although ffmpeg is there"; else has "package ffmpeg"; fi; ok "hint about ffmpeg"
cards() { FAKE_GPUS="$1" ex "$TS" check; has "$2"; ok "check: $2"; }
cards "Tesla P40|6.1|24576|5" "Tesla P40, 24 GB - can be used"
cards "Tesla P40|6.1|22919|5" "Error correction (ECC)"; [ $RC = 0 ] || bad "P40 with ECC refused"
cards "GeForce GTX 1080 Ti|6.1|11264|5" "11 GB - can be used"
cards "GeForce GTX 1070|6.1|8192|5" "too little memory: about 10 GB"; [ $RC != 0 ] || bad "GTX 1070 accepted"
cards "Tesla P100-PCIE-16GB|6.0|16384|5" "16 GB - can be used"
cards "Tesla P100-PCIE-12GB|6.0|12288|5;Tesla P100-PCIE-12GB|6.0|12288|5" "12 GB - can be used"
cards "GeForce RTX 3060|8.6|12288|5" "is not a Pascal card"
cards "Tesla P100-PCIE-16GB|6.0|16384|5;Tesla P100-PCIE-16GB|6.0|16384|5" "This computer can run Tenseries."
FAKE_GPUS="" ex "$TS" check; has "no NVIDIA card"; FAKE_DRIVER=470.1 ex "$TS" check; has "too old"; ok "driver problems"
ex "$TS" setup; [ $RC != 0 ] || bad "setup without a terminal"; has "no terminal"; ok "setup without a terminal stops"; fi

K=; url="http://127.0.0.1:$PORT"
ask() { curl -s -m 20 -H "Authorization: Bearer $1" -H 'Content-Type: application/json' -d "{\"model\":\"$2\",\"messages\":[]}" "$url/v1/chat/completions"; }
if [ $PART = life ]; then
ex "$TS" setup --yes --port $PORT; [ $RC = 0 ] || bad setup; has "Ready."; ok "setup: download with resume, checksum, start"
[ "$(stat -c %a "$HOME/.config/tenseries/api_key")" = 600 ] || bad "key file is readable for others"
K="$("$TS" key)"
ask "$K" qwen4-35b-a3b > "$W/out"; has "hello from qwen4-35b-a3b"; ask wrong qwen4 > "$W/out"; has "Invalid API Key"; ok "request with the key, none without"
curl -s "$url/monitor" > "$W/out"; has "Tenseries monitor"; ok "monitor page"
ss -ltn | grep -q "127.0.0.1:$PORT " || bad "listens on more than this computer"; ok "only reachable from this computer"
ex "$TS" restart; has "Ready."; ex "$TS" status; has "ready"; has "50% of its 22 GB table"; V="$(cat "$U/VERSION")"; grep -qF "tenseries $V on" "$HOME"/.config/tenseries/logs/* 2>/dev/null || "$TS" logs 2>/dev/null | grep -qF "tenseries $V on" || bad "wrong version in the log"; ok "restart, status with the state of the table"
kill -KILL "$(cat "$HOME/.config/tenseries/tenseries.pid")"; sleep 0.5; ex "$TS" start; has "Ready."; [ "$(pgrep -fc "^$HOME/.*bin/pe-")" = 1 ] || bad "old engine still running"; ok "start after a crash of the server"
"$TS" stop > /dev/null; python3 -m http.server --bind 127.0.0.1 $((PORT+1)) > /dev/null 2>&1 & BP=$!; sleep 1.5
ex "$TS" start; kill $BP; [ $RC != 0 ] || bad "engine port in use"; has "used by another program"; ok "clear message when an engine port is in use"
sleep 0.5; "$TS" stop > /dev/null; PE_RAM_RESERVE_GB=5000 ex timeout 60 "$TS" start; [ $RC = 1 ] || bad "start without enough memory: exit code $RC"; has "worst case"; has "no model is running yet"; "$TS" stop > /dev/null; ok "too little memory: not started, with the reason"
sleep 0.5; ex "$TS" start; has "Ready."
ex sh "$U/install.sh" --no-setup; ex "$TS" restart; has "Ready."; [ "$("$TS" key)" = "$K" ] || bad "key changed"; ok "update keeps key and settings"
fi
if [ $PART = models ]; then
ex "$TS" setup --yes --port $PORT --model qwen4-35b-a3b --no-start; [ $RC = 0 ] || bad setup; K="$("$TS" key)"
ex "$TS" setup --yes --model muse-glimmer-1.5-30b; [ $RC = 0 ] || bad "switch model"; ask "$K" muse-glimmer > "$W/out"; has "hello from muse"; ok "switch to the other model, same key and port"
rm -rf "$HOME/.local/share/tenseries/models"; mkdir "$W/mine"; find "$W/www" -name '*.gguf' -exec cp {} "$W/mine/" \;
MINE="$(cd "$W/mine" && sha256sum *)"
ex "$TS" setup --yes --no-download; [ $RC != 0 ] || bad "missing files accepted"; has "model files are missing"; ok "no download when told so"
ex "$TS" setup --yes --have "$W/mine"; [ $RC = 0 ] || bad "own files"; has "using $W/mine"; ok "model files from another folder"
ex "$TS" uninstall --yes --models; has "was removed"; [ ! -e "$TS" ] && [ ! -e "$HOME/.config/tenseries" ] && [ ! -e "$HOME/.local/share/tenseries" ] || bad "files left"
[ -n "$MINE" ] && [ "$(cd "$W/mine" && sha256sum *)" = "$MINE" ] || bad "own model files deleted"; ! curl -s -m 3 "$url/health" >/dev/null || bad "still running"; ok "uninstall leaves nothing, own model files stay"; fi
if [ $PART = cards ]; then
FAKE_GPUS="Quadro P6000|6.1|24576|700" ex sh "$U/install.sh" --yes --port $PORT; [ $RC = 0 ] || bad "desktop on the card"; has "set to 598,016 tokens"; ok "less context memory when the desktop uses the card"
CFG="$HOME/.config/tenseries/config.json"
layout() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1]))["deployments"]; got=sorted((x["backend"],x["gpus"],x["options"].get("PE_MMPROJ_CPU")) for x in d); assert got==json.loads(sys.argv[2]) or [list(g) for g in got]==json.loads(sys.argv[2]), got' "$CFG" "$1" || bad "card layout"; }
FAKE_GPUS="Quadro P6000|6.1|24576|23000" ex "$TS" setup --yes --model qwen4-35b-a3b --no-start; [ $RC = 0 ] || bad "same settings kept"; ok "settings of an existing setup are kept"
FAKE_GPUS="Quadro P6000|6.1|24576|5" ex "$TS" setup --yes --model cascade-3-30b-a3b; [ $RC = 0 ] || bad "Cascade"; has "Ready."; layout '[["cascade_sm61",[0],null]]'; ok "P6000: Cascade 3"
if grep -qw avx2 /proc/cpuinfo; then FAKE_GPUS="Quadro P6000|6.1|24576|900" ex "$TS" setup --yes --model nemochonk-nano-95b; [ $RC = 0 ] || bad "NemoChonk"; has "more slowly"; has "Ready."; layout '[["nemo_sm61",[0],null]]'; [ "$(find "$HOME/.local/share/tenseries/models" -path '*NemoChonk*' -type f | wc -l)" = 3 ] || bad "NemoChonk files"; ok "P6000: NemoChonk, files from two sources"; fi
FAKE_GPUS="Quadro P6000|6.1|24576|5" ex "$TS" setup --yes --model cascade-3-30b-a3b; [ $RC = 0 ] || bad "back to Cascade"
FAKE_GPUS="GeForce GTX 1080 Ti|6.1|11264|5" ex "$TS" setup --yes --model cascade-3-30b-a3b; [ $RC != 0 ] || bad "Cascade on 11 GB"; has "does not run on these cards"; ok "1080 Ti: Cascade 3 refused"
FAKE_GPUS="GeForce GTX 1080 Ti|6.1|11264|900" ex "$TS" setup --yes; [ $RC = 0 ] || bad "1080 Ti"; has "more slowly"; layout '[["muse_sm61",[0],"1"]]'; ok "1080 Ti: Muse, image encoder on the CPU, note about the desktop"
FAKE_GPUS="Tesla P100-PCIE-16GB|6.0|16384|5" ex "$TS" setup --yes; [ $RC = 0 ] || bad "one P100"; layout '[["muse_sm60",[0],"0"]]'; ok "one P100: Muse"
"$TS" uninstall --yes --models > /dev/null
FAKE_GPUS="Quadro GP100|6.0|16384|5;Tesla P100-PCIE-16GB|6.0|16384|5;Quadro P6000|6.1|24576|5" ex sh "$U/install.sh" --yes --port $PORT; [ $RC = 0 ] || bad "three cards"; has "Ready."
python3 -c 'import json,sys; d=json.load(open(sys.argv[1]))["deployments"]; assert sorted((x["backend"],tuple(x["gpus"])) for x in d)==[("muse_tp",(0,1)),("qwen4_sm61",(2,))],d' "$HOME/.config/tenseries/config.json" || bad "card layout"; ok "three cards: one model on the pair, one on the third"
fi
