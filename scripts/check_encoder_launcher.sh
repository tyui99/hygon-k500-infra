#!/usr/bin/env bash
# Exercise actual exec arguments with an isolated dummy binary, no device needed.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/venv/lib/python3.11/site-packages" "$work/venv/bin" "$work/src/omni/sglang_omni/utils"
touch "$work/.ready" "$work/venv/lib/python3.11/site-packages/flash_attn_2_cuda.so"
echo 'def _mono_48k_to_16k(' >"$work/src/omni/sglang_omni/utils/audio.py"
printf '%s\n' '#!/bin/bash' 'echo "$*"' >"$work/venv/bin/sgl-omni"
chmod +x "$work/venv/bin/sgl-omni"
export K100_CARD=0 K100_WORK="$work"
unset K100_GRAPH_BENCH K100_INLINE_AUDIO
run() { bash "$repo/scripts/runtime.sh"; }
args=$(run)
[[ "$args" == *"--asr.engine.max_running_requests 1 "* ]]
[[ "$args" == *"--asr.engine.disable_cuda_graph true"* ]]
[[ "$args" == *"--asr.factory.enable_encoder_cuda_graph false"* ]]
[[ "$args" != *enable_pre_lm_encoder* ]]
if K100_GRAPH_BENCH=1 run >/dev/null 2>&1; then exit 1; fi
# Stub only the successful preflight, after verifying rejection above.
printf '%s\n' '#!/bin/bash' 'exit 0' >"$work/venv/bin/git"
chmod +x "$work/venv/bin/git"
args=$(K100_GRAPH_BENCH=1 K100_INLINE_AUDIO=1 run)
for value in 'max_running_requests 4' 'cuda_graph_backend_decode full' \
             'cuda_graph_backend_prefill breakable' 'enable_pre_lm_encoder false' \
             'enable_encoder_cuda_graph true' 'disable_cuda_graph false'; do
    [[ "$args" == *".$value"* ]]
done
if K100_INLINE_AUDIO=bad run 2>/dev/null; then exit 1; fi
if K100_GRAPH_BENCH=bad run 2>/dev/null; then exit 1; fi
echo "PASS serial defaults, graph profile, inline audio, invalid options"
args=$(K100_GRAPH_BENCH=1 K100_INLINE_AUDIO=1 K100_SINGLE_PREFILL=1 run)
[[ "$args" == *"--asr.engine.prefill_max_requests 1"* ]]
if K100_SINGLE_PREFILL=bad run 2>/dev/null; then exit 1; fi
echo 'PASS single prefill'
