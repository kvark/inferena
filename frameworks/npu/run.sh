#!/usr/bin/env bash
# npu benchmark runner wrapper.
# The library drives the NPU through its kernel driver (AMD XDNA and Intel
# NPU 4 on Linux, the Apple Neural Engine, Qualcomm Hexagon on Android); it
# needs no vendor SDK. On Linux the user needs access to /dev/accel/accel0,
# usually through the `render` group.
# Usage: ./run.sh <model_name>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODEL="${1:-SmolLM2-135M}"

source "$ROOT_DIR/scripts/cargo-rev.sh"
export FRAMEWORK_REV=$(cargo_rev_short npu "$ROOT_DIR")

EXE=""
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) EXE=.exe ;;
esac

echo "[npu] Building release binary..." >&2
cargo build --release --manifest-path "$ROOT_DIR/Cargo.toml" -p inferena-npu 2>&1 >&2

exec "$ROOT_DIR/target/release/inferena-npu${EXE}" "$MODEL"
