#!/usr/bin/env bash
# start.sh — run build/metal-g4, building it first when needed. Behaves like ./build/metal-g4, e.g.
#   ./start.sh serve -m gemma-4-31B-it-q4k --min-p 0.05
#   ./start.sh help
# It checks the platform and build tools, (re)configures and builds incrementally (quiet unless
# something fails), then replaces itself with build/metal-g4.
#
# Defaults from defaults.conf (next to this script; local, git-ignored, created as a commented template
# when missing, never overwritten) are inserted before your arguments: the [all]
# section for every command, [<command>] for that command. metal-g4 uses the last occurrence of a flag,
# so anything on the command line overrides the file. help / version ignore the file.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -t 2 && -z "${NO_COLOR:-}" ]]; then RED=$'\e[1;31m' DIM=$'\e[2m' OFF=$'\e[0m'; else RED= DIM= OFF=; fi
die() {
  printf '%serror:%s %s\n' "$RED" "$OFF" "$1" >&2
  shift
  for line in "$@"; do printf '       %s\n' "$line" >&2; done
  exit 1
}

# ---- platform ----
[[ "$(uname -s)" == Darwin ]] || die "metal-g4 runs on macOS only."
[[ "$(uname -m)" == arm64 ]] || die "metal-g4 needs an Apple Silicon Mac (this is $(uname -m))."
macos="$(sw_vers -productVersion)"
(( ${macos%%.*} >= 26 )) || die "metal-g4 needs macOS 26 or newer (Metal 4); this Mac runs macOS $macos."

# ---- tools ----
xcode-select -p >/dev/null 2>&1 ||
  die "the Xcode command line tools are missing." "Install them with:  xcode-select --install"
xcrun -f metal >/dev/null 2>&1 ||
  die "the Metal shader compiler (xcrun metal) is missing." \
    "Install Xcode from the App Store, or download the toolchain with:" \
    "  xcodebuild -downloadComponent MetalToolchain"
command -v cmake >/dev/null 2>&1 ||
  die "CMake is missing." "Install it with:  brew install cmake   (or from https://cmake.org/download)"
cmv="$(cmake --version | head -1 | awk '{print $3}')"
IFS=. read -r cmaj cmin _ <<<"$cmv"
(( cmaj > 3 || (cmaj == 3 && cmin >= 24) )) ||
  die "CMake $cmv is too old; metal-g4 needs 3.24 or newer." "Update it with:  brew upgrade cmake"

# ---- build ----
log="$(mktemp -t g4-build)"
trap 'rm -f "$log"' EXIT
fail() {
  printf '%serror:%s %s\n' "$RED" "$OFF" "$1" >&2
  printf '%s--- last lines of the build output ---%s\n' "$DIM" "$OFF" >&2
  tail -n 40 "$log" >&2
  exit 1
}
# The binary records the source directory (models/, cache/ are found through it): reconfigure
# when the repository was moved since the last configure.
if [[ -f build/CMakeCache.txt ]] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$PWD\$" build/CMakeCache.txt; then
  rm -rf build/CMakeCache.txt build/CMakeFiles
fi
if [[ ! -f build/CMakeCache.txt ]]; then
  printf '%sg4: configuring and building (first time, about a minute)...%s\n' "$DIM" "$OFF" >&2
  cmake -S . -B build >"$log" 2>&1 || fail "configuring the build failed."
fi
cmake --build build -j "$(sysctl -n hw.ncpu)" >"$log" 2>&1 || fail "building metal-g4 failed."

# ---- defaults.conf: create a commented template when missing (never overwrites an existing file) ----
if [[ ! -f defaults.conf ]]; then
  cat >defaults.conf <<'CONF'
# defaults.conf — defaults for ./start.sh (local, git-ignored). Arguments on the command line override
# them; metal-g4 uses the last occurrence of a flag. One or more flags per line, "# ..." starts a comment.
#   [all]        applies to every command
#   [<command>]  applies only to that command (serve, run, bench, ...)
# Values can't contain spaces, and on/off flags (--think, --no-checkpoint, ...) can't be switched
# off again from the command line: remove them here instead. `./start.sh models` lists your models.

[all]
# --ctx 32768
# --cache-size 16G

[serve]
# -m <model name>
# --min-p 0.05
# --dry 0.8
# --xtc 0.5
# --think

[run]
# -m <model name>
# --min-p 0.05

[bench]
# -m <model name>
CONF
  printf '%sg4: created defaults.conf (defaults for start.sh, all commented out)%s\n' "$DIM" "$OFF" >&2
fi

# ---- defaults from defaults.conf ----
if [[ $# -gt 0 && -f defaults.conf && "$1" != help && "$1" != version && "$1" != -h && "$1" != --help && "$1" != --version ]]; then
  cmd="$1"
  shift
  defaults=()   # [all]: marked, so a command that doesn't use one of them ignores it
  cmd_defaults=()  # [<command>]: checked like flags typed on the command line
  section=""
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"                                   # strip comments
    line="${line#"${line%%[![:space:]]*}"}"              # trim
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" ]] && continue
    if [[ "$line" =~ ^\[(.+)\]$ ]]; then
      section="${BASH_REMATCH[1]}"
    elif [[ "$section" == all ]]; then
      read -ra parts <<<"$line"
      defaults+=("${parts[@]}")
    elif [[ "$section" == "$cmd" ]]; then
      read -ra parts <<<"$line"
      cmd_defaults+=("${parts[@]}")
    fi
  done <defaults.conf
  if (( ${#defaults[@]} + ${#cmd_defaults[@]} )); then
    [[ -t 2 ]] && printf '%sdefaults.conf: %s%s\n' "$DIM" "${defaults[*]} ${cmd_defaults[*]}" "$OFF" >&2
    all=()
    (( ${#defaults[@]} )) && all=(--defaults-all "${defaults[@]}" --defaults-end)
    set -- "$cmd" ${all[@]+"${all[@]}"} ${cmd_defaults[@]+"${cmd_defaults[@]}"} "$@"
  else
    set -- "$cmd" "$@"
  fi
fi

exec ./build/metal-g4 "$@"
