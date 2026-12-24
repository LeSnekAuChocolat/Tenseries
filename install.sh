#!/bin/sh
# SPDX-License-Identifier: MPL-2.0
# tenseries installer. Installs into your home folder; needs no root and changes nothing else on the system.
#   program   ~/.local/share/tenseries        settings  ~/.config/tenseries        command  ~/.local/bin/tenseries
# Can be run again at any time: it then updates the program and keeps settings and models.
# Options:  --no-setup   only install or update, do not start the setup
#           everything else is passed on to `tenseries setup` (for example --yes or --models-dir /data/models)
# env: TENSERIES_PACKAGE=file.tar.xz (install this file instead of downloading)   TENSERIES_VERSION=v0.1.0 (default: newest)
set -eu

main() {
REPO="${TENSERIES_REPO:-LeSnekAuChocolat/Tenseries}"
DATA="${TENSERIES_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/tenseries}"
BINDIR="${TENSERIES_BIN:-$HOME/.local/bin}"
stop() { printf '\nStopped: %s\n' "$1" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

[ "$(id -u)" != 0 ] || [ "${TENSERIES_ALLOW_ROOT:-0}" = 1 ] || stop "please run this as your normal user, without sudo."
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || stop "Tenseries runs on 64-bit Linux on Intel or AMD processors only."
miss=""; for p in tar xz python3 sha256sum; do have $p || miss="$miss $p"; done
[ -n "${TENSERIES_PACKAGE:-}" ] || have curl || miss="$miss curl"
if [ -n "$miss" ]; then
  if have apt-get; then hint="sudo apt-get install curl tar xz-utils python3"
  elif have dnf; then hint="sudo dnf install curl tar xz python3"
  elif have pacman; then hint="sudo pacman -S curl tar xz python"
  else hint="install them with your package manager"; fi
  stop "these programs are missing:$miss
Install them with:   $hint
(sudo is needed because this adds programs to the system) and run the installer again."
fi
python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' || stop "Python 3.8 or newer is needed."
glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | cut -d' ' -f2 || true)"
[ -n "$glibc" ] || stop "this distribution does not use glibc (for example Alpine) and is not supported."
[ "$(printf '%s\n2.35\n' "$glibc" | sort -V | head -n1)" = 2.35 ] || stop "this Linux version is too old (glibc $glibc, 2.35 is needed). Ubuntu 22.04, Debian 12, Fedora 36 or newer work."
grep -qw avx /proc/cpuinfo || stop "the processor has no AVX. Processors from about 2011 on have it."
have nvidia-smi && nvidia-smi -L >/dev/null 2>&1 || stop "the NVIDIA driver is not installed or does not answer.
On Ubuntu: open \"Additional Drivers\", choose version 580 (or 535), restart the computer, then run the installer again.
Version 580 is the last driver series for Pascal cards."

mkdir -p "$DATA/app"
tmp="$(mktemp -d "$DATA/app/.new.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
if [ -n "${TENSERIES_PACKAGE:-}" ]; then
  pkg="$TENSERIES_PACKAGE"; [ -f "$pkg" ] || stop "$pkg does not exist."
  sum="$pkg.sha256"
else
  if [ -n "${TENSERIES_VERSION:-}" ]; then base="https://github.com/$REPO/releases/download/$TENSERIES_VERSION"
  else base="https://github.com/$REPO/releases/latest/download"; fi
  pkg="$tmp/tenseries-linux-x86_64.tar.xz"; sum="$pkg.sha256"
  echo "Downloading Tenseries ..."
  curl -fL --retry 5 --progress-bar -o "$pkg" "$base/tenseries-linux-x86_64.tar.xz" || stop "the download failed. Check the internet connection and run the installer again."
  curl -fsSL --retry 5 -o "$sum" "$base/tenseries-linux-x86_64.tar.xz.sha256" || stop "the checksum could not be downloaded. Run the installer again."
fi
[ "$(sha256sum < "$pkg" | cut -d' ' -f1)" = "$(cut -d' ' -f1 < "$sum")" ] || stop "the downloaded file is damaged. Run the installer again."
echo "Unpacking ..."
mkdir "$tmp/x"; tar -xJf "$pkg" -C "$tmp/x" --strip-components=1 || stop "unpacking failed. Is the disk full?"
v="$(cat "$tmp/x/VERSION")"
for l in "$tmp"/x/bin/pe-*; do
  if ldd "$l" 2>/dev/null | grep -v libcuda.so | grep 'not found' >&2; then stop "libraries are missing on this system (see the lines above)."; fi
done

# a new folder per installation, then one switch: an interrupted update never leaves a half-installed program
dir="$DATA/app/$v-$(date +%Y%m%d%H%M%S)"; mv "$tmp/x" "$dir"
old="$(readlink "$DATA/current" 2>/dev/null || true)"
ln -s "$dir" "$tmp/link"; mv -Tf "$tmp/link" "$DATA/current"
mkdir -p "$BINDIR"
if [ -e "$BINDIR/tenseries" ] && [ ! -L "$BINDIR/tenseries" ]; then stop "$BINDIR/tenseries exists and is not from this installer. Move it away and run the installer again."; fi
ln -sfn "$DATA/current/tenseries" "$BINDIR/tenseries"
for d in "$DATA"/app/*; do [ "$d" = "$dir" ] || [ "$d" = "$old" ] || rm -rf "$d"; done     # keep the version before this one
echo "Tenseries $v is installed."
case ":$PATH:" in *":$BINDIR:"*) ;; *)
  echo "Note: open a new terminal before you use the command \`tenseries\`. If it is still not found, use $BINDIR/tenseries" ;; esac

if [ "${1:-}" = --no-setup ]; then return; fi
rm -rf "$tmp"; trap - EXIT
echo; exec "$BINDIR/tenseries" setup "$@"
}
main "$@"
