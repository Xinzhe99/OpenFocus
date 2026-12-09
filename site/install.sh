#!/bin/sh
# OpenFocus installer for macOS and Linux.
set -eu

SITE="https://openfocus.top"
API="$SITE/api/latest"
DRY=0

case "${1:-}" in
  "") ;;
  --dry-run) DRY=1 ;;
  *) printf 'OpenFocus: unknown argument: %s (supported: --dry-run)\n' "$1" >&2; exit 2 ;;
esac

say() { printf '%s\n' "$@"; }
fail() { printf 'OpenFocus: %s\n' "$*" >&2; exit 1; }
dry_or_fail() {
  if [ "$DRY" = 1 ]; then
    say "$1"
    [ -n "${2:-}" ] && say "$2"
    exit 0
  fi
  fail "$3"
}

tmp="" stage_dir="" stage="" backup="" target="" mutating=0 installed=0
cleanup() {
  [ -n "$tmp" ] && rm -rf "$tmp" 2>/dev/null || true
  [ -n "$stage" ] && rm -rf "$stage" 2>/dev/null || true
  if [ "$installed" = 0 ] && [ "$mutating" = 1 ]; then
    [ -n "$target" ] && rm -rf "$target" 2>/dev/null || true
    if [ -n "$backup" ] && { [ -e "$backup" ] || [ -L "$backup" ]; }; then
      mv "$backup" "$target" 2>/dev/null || printf 'OpenFocus: previous installation preserved at %s\n' "$backup" >&2
    fi
  fi
  [ -n "$stage_dir" ] && rmdir "$stage_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

os=$(uname -s 2>/dev/null || echo unknown)
arch=$(uname -m 2>/dev/null || echo unknown)
say "OpenFocus installer — $os/$arch"

case "$os" in
  MINGW*|MSYS*|CYGWIN*)
    say "Windows detected. Run this in PowerShell instead:" "  irm https://openfocus.top/install.ps1 | iex"
    exit 0 ;;
  Darwin|Linux) ;;
  *) fail "unsupported platform: $os" ;;
esac

if [ "$os" = "Linux" ]; then
  if command -v pipx >/dev/null 2>&1; then
    [ "$DRY" = 1 ] && { say "Would install the CLI in an isolated pipx environment:" "  pipx install --force openfocus"; exit 0; }
    say "Installing the OpenFocus CLI with pipx..."
    pipx install --force openfocus \
      || fail "pipx could not install OpenFocus. Check the network and pipx's own configuration, then retry."
    say "Done. Run: openfocus --help" "If the command is not found, add $HOME/.local/bin to PATH."
    exit 0
  fi

  command -v python3 >/dev/null 2>&1 || dry_or_fail \
    "python3 is not installed." "Install Python 3.10+ and pipx, then rerun this installer." \
    "Python 3.10+ is required. Install python3 and pipx (https://pipx.pypa.io/stable/installation/), then rerun."
  python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1 \
    || { pv=$(python3 -V 2>&1 || true); dry_or_fail "Found $pv; OpenFocus requires Python 3.10 or newer." "" "Python 3.10+ is required (found $pv)."; }
  python3 -c 'import ensurepip, venv' >/dev/null 2>&1 || dry_or_fail \
    "python3 is present but its venv/ensurepip support is missing." \
    "Install pipx (recommended) or your distribution's python3-venv package, then rerun." \
    "cannot create an isolated environment (venv/ensurepip missing). Install pipx (https://pipx.pypa.io/stable/installation/) or your distribution's python3-venv package, then rerun. No system-wide pip install is attempted."

  base="$HOME/.local/share/openfocus" venv="$base/venv" linkdir="$HOME/.local/bin" link="$linkdir/openfocus"
  if [ "$DRY" = 1 ]; then
    say "Would create an isolated virtual environment:" \
      "  python3 -m venv $venv" \
      "  $venv/bin/python -m pip install --upgrade openfocus" \
      "Would link $link to $venv/bin/openfocus." \
      "System Python is not modified."
    exit 0
  fi

  say "Installing the OpenFocus CLI in an isolated virtual environment..."
  mkdir -p "$base" || fail "cannot create $base"
  target="$venv" backup="$base/venv.previous.$(date +%Y%m%d%H%M%S).$$"
  if [ -e "$venv" ] || [ -L "$venv" ]; then
    mv "$venv" "$backup" || fail "cannot preserve the existing CLI environment at $venv"
  fi
  mutating=1
  python3 -m venv "$venv" || fail "could not create the virtual environment at $venv"
  "$venv/bin/python" -m pip install --upgrade openfocus \
    || fail "pip could not install OpenFocus in the isolated environment. Check the network, then retry."
  [ -x "$venv/bin/openfocus" ] || fail "the openfocus command was not installed in $venv/bin"
  installed=1
  [ -e "$backup" ] && { rm -rf "$backup" || say "warning: could not remove the previous environment at $backup"; }

  mkdir -p "$linkdir" || say "warning: cannot create $linkdir"
  if [ -e "$link" ] && [ ! -L "$link" ]; then
    say "Installed: $venv/bin/openfocus" "Not replacing the existing file $link (it is not a symlink). Move it aside, then run:" "  ln -sfn \"$venv/bin/openfocus\" \"$link\""
  elif ln -sfn "$venv/bin/openfocus" "$link" 2>/dev/null; then
    say "Installed: $link"
    case ":${PATH:-}:" in
      *":$linkdir:"*) say "Done. Run: openfocus --help" ;;
      *) say "Add $linkdir to PATH, then run: openfocus --help" "  export PATH=\"$linkdir:\$PATH\"" ;;
    esac
  else
    say "Installed: $venv/bin/openfocus" "Could not create $link. Add $venv/bin to PATH or use the full path above."
  fi
  exit 0
fi

command -v curl >/dev/null 2>&1 || fail "curl is required"
command -v unzip >/dev/null 2>&1 || fail "unzip is required"
case "$arch" in
  arm64|aarch64)
    kind="macos-zip"
    ;;
  x86_64)
    # Rosetta 2 on Apple Silicon reports x86_64; prefer the native arm64 build there.
    if [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
      say "Apple Silicon detected via Rosetta 2; selecting native Apple Silicon build."
      kind="macos-zip"
    else
      kind="macos-intel-zip"
    fi
    ;;
  *)
    fail "unsupported macOS architecture: $arch (supported: arm64, x86_64)"
    ;;
esac

say "Reading the latest release..."
json=$(curl -fsSL "$API") || fail "cannot reach $SITE"
tag=$(printf '%s' "$json" | sed -n 's/.*"tag": *"\([^"]*\)".*/\1/p' | head -1)
[ -n "$tag" ] || fail "cannot read the latest release tag"

url="$SITE/download/latest/$kind"
dest="$HOME/Applications/OpenFocus.app"
say "Latest release: $tag" "Download: $url" "Install to: $dest"
[ "$DRY" = 1 ] && { say "Would download the archive, verify the app bundle, stage a complete copy," "then replace the existing app. A failed replacement restores the previous app."; exit 0; }

tmp=$(mktemp -d) || fail "cannot create a temporary directory"
say "Downloading..."
curl -fL --progress-bar "$url" -o "$tmp/OpenFocus.zip" || fail "download failed"
unzip -q "$tmp/OpenFocus.zip" -d "$tmp" || fail "cannot unpack the archive"

app=$(find "$tmp" -maxdepth 3 -type d -name 'OpenFocus.app' | head -1)
[ -n "$app" ] || fail "OpenFocus.app was not found in the archive"
mkdir -p "$HOME/Applications" || fail "cannot create $HOME/Applications"
stage_dir=$(mktemp -d "$HOME/Applications/.OpenFocus.install.XXXXXXXX") || fail "cannot create a staging directory in $HOME/Applications"
stage="$stage_dir/OpenFocus.app"
say "Staging the new app..."
if command -v ditto >/dev/null 2>&1; then
  ditto "$app" "$stage" || fail "could not stage the new app; the existing installation was not changed"
else
  cp -R "$app" "$stage" || fail "could not stage the new app; the existing installation was not changed"
fi
[ -f "$stage/Contents/Info.plist" ] && [ -x "$stage/Contents/MacOS/OpenFocus" ] \
  || fail "the staged app is incomplete; the existing installation was not changed"
xattr -cr "$stage" 2>/dev/null || true

target="$dest" had_previous=0
if [ -e "$dest" ] || [ -L "$dest" ]; then
  had_previous=1 backup="$stage_dir/previous.app"
  mv "$dest" "$backup" || fail "cannot move the existing app aside; it was not changed"
fi
mutating=1
if ! mv "$stage" "$dest"; then
  if [ "$had_previous" = 1 ] && { [ -e "$backup" ] || [ -L "$backup" ]; }; then
    mv "$backup" "$dest" && { backup=""; fail "could not install the new app; the previous installation was restored"; }
    fail "could not install the new app or restore the previous one. The previous app is preserved at: $backup"
  fi
  fail "could not install the new app; no previous installation was present"
fi
installed=1 stage=""
if [ "$had_previous" = 1 ] && { [ -e "$backup" ] || [ -L "$backup" ]; }; then
  rm -rf "$backup" || say "warning: could not remove the old app backup at $backup"
  backup=""
fi

say "Installed: $dest" "The app is not notarized. If macOS blocks it, use System Settings → Privacy & Security → Open Anyway."
open "$dest" 2>/dev/null || true
