#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${K100_WORK:?set K100_WORK}
if [[ $# != 2 || "$work" != /* || "$1" != /* || ! "$2" =~ ^[01]$ ]]; then
    echo "Usage: bash serve.sh NEW_ARM_ABSOLUTE_DIR 0|1" >&2
    exit 2
fi
: "${K500_ASR_CHECKPOINT:?set a pinned Qwen3-ASR-1.7B checkpoint directory}"
[[ $K500_ASR_CHECKPOINT = /* && -f "$K500_ASR_CHECKPOINT/config.json" && -f "$work/.ready" ]]
umask 077
mkdir -m 700 -- "$1"
export K500_ASR_OVERLAY=$1 K500_ASR_DECODE_GRAPH=$2 K100_GRAPH_BENCH=1
cp -R "$work/src/omni/sglang_omni" "$work/src/hcu/hcu_sglang" "$1/"
git -C "$1" apply "$here/service-compat.patch"
case "${K500_ASR_EXACT_BS3-0}" in
    0) ;;
    1)
        [[ "$2" == 1 ]] || { echo "Exact buckets require Decode replay" >&2; exit 2; }
        git -C "$1" apply "$here/exact-bs3.patch"
        ;;
    *) echo "K500_ASR_EXACT_BS3 must be 0 or 1" >&2; exit 2 ;;
esac
case "${K500_ASR_PAIRED-0}" in
    0) cp "$here/device_probe.py" "$1/" ;;
    1)
        [[ "$2" == 1 && -f "$1/../fixed.private" ]] || {
            echo "Offline replay requires graph mode and a private control file" >&2
            exit 2
        }
        cp "$here/paired_step.py" "$1/device_probe.py"
        ;;
    prefill) cp "$here/fixed_prefill.py" "$1/device_probe.py" ;;
    *) echo "K500_ASR_PAIRED must be 0, 1 or prefill" >&2; exit 2 ;;
esac
printf '\nimport device_probe\n' >> "$1/sglang_omni/model_runner/sglang_model_runner.py"
export K100_SINGLE_PREFILL=0 K100_INLINE_AUDIO=0 K100_DISABLE_RADIX=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec bash "$here/../../scripts/runtime.sh"
