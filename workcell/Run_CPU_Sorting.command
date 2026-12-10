#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sim_dir="$PWD"
export PHASE2_ENV_DIR="$sim_dir/cpu_env"
checkout_path="$(/usr/bin/python3 cpu_setup.py checkout)"
export PHASE2_REPO="$checkout_path"
/usr/bin/python3 ../scripts/prepare_weights.py
source_path="$(/usr/bin/python3 cpu_setup.py overlay)"
export PHASE2_SOURCE_DIR="$source_path"
interface_key="$(/usr/bin/python3 cpu_setup.py interface-key)"
export PHASE2_INTERFACE_KEY="$interface_key"
export ROS_DOMAIN_ID="${CPU_SORT_DOMAIN:-94}"
export ROS_LOCALHOST_ONLY=1
export PIXI_HOME="${PIXI_HOME:-$sim_dir/cpu_env/runtime/pixi-home}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$sim_dir/cpu_env/runtime/cache}"
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-$XDG_CACHE_HOME/pixi}"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export HF_HUB_OFFLINE=1
export HF_HOME="$XDG_CACHE_HOME/huggingface"
if [[ -z "${PIXI_BIN:-}" ]]; then
  if [[ -x "$sim_dir/ros_env/bin/pixi" ]]; then
    export PIXI_BIN="$sim_dir/ros_env/bin/pixi"
  elif command -v pixi >/dev/null; then
    export PIXI_BIN="$(command -v pixi)"
  else
    tools_dir="$PHASE2_ENV_DIR/runtime/tools"
    mkdir -p "$tools_dir"
    if [[ ! -x "$tools_dir/pixi" ]]; then
      temp="$(mktemp -d "$tools_dir/install.XXXXXXXX")"
      trap 'rm -rf "$temp"' EXIT
      curl -fsSL --retry 2 https://github.com/prefix-dev/pixi/releases/download/v0.86.0/pixi-aarch64-apple-darwin.tar.gz -o "$temp/pixi.tar.gz"
      (cd "$temp" && echo "ea7b162dc8be92d8d7aa104cf8e4a8f53864535dc4c06f9c00d8ae302012414f  pixi.tar.gz" | shasum -a 256 -c -)
      tar -xzf "$temp/pixi.tar.gz" -C "$temp" pixi
      mv "$temp/pixi" "$tools_dir/pixi"
      rm -rf "$temp"
      trap - EXIT
    fi
    export PIXI_BIN="$tools_dir/pixi"
  fi
fi
if [[ "${1:-}" == "--vision-check" ]]; then
  shift
  exec bash "$sim_dir/run_phase2_mac.sh" "$PHASE2_REPO" cpu_vision_check.py "$@"
elif [[ $# -eq 0 ]]; then
  exec bash "$sim_dir/run_phase2_mac.sh" "$PHASE2_REPO" cpu_sort.py --scene mixed_eight --carry-route shortcut
else
  exec bash "$sim_dir/run_phase2_mac.sh" "$PHASE2_REPO" cpu_sort.py "$@"
fi
