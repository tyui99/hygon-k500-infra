#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
repo=$(cd "$(dirname "$0")/.." && pwd)
work=${K100_WORK:?set K100_WORK}
card=${K100_CARD:?select an authorized idle card index}
[[ "$card" =~ ^[0-9]+$ && "$work" = /* && -f "$work/.ready" ]]
cd "$work"
export VIRTUAL_ENV="$work/venv" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PATH="$VIRTUAL_ENV/bin:$PATH"
export HIP_VISIBLE_DEVICES="$card" CUDA_VISIBLE_DEVICES="$card"
export PYTHONPATH="$work/src/audio/src:$work/src/aiter:/opt/hyhal/share/amd_smi:$work/src/adapter"
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MAX_JOBS=4
export XDG_CACHE_HOME="$work/cache" TRITON_CACHE_DIR="$work/cache/triton"
export HF_HOME="$work/cache/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export AITER_JIT_DIR="$work/cache/aiter" TVM_FFI_CACHE_DIR="$work/cache/tvm"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1
export TORCH_EXTENSIONS_DIR="$work/cache/extensions" PYTHONPYCACHEPREFIX="$work/cache/pyc"
export SGLANG_PLUGINS=hcu HCU_ADAPTER_HOST=sglang HCU_REQUIRE_NATIVE=0
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_ENABLE_METADATA_GLUE_GRAPH=0
export HCU_SLIMQUANT=0 SGLANG_KDA_USE_CAUSAL_CONV1D_HCU=0
export SGLANG_USE_AITER=0 SGLANG_USE_FUSED_RMS_ROTARY=0 SGLANG_HCU_USE_LIGHTOP_ROPE=0
export HCU_SILU_MUL_IMPL=triton HCU_RMS_NORM_IMPL=triton HCU_FUSED_ADD_RMS_IMPL=triton HCU_FA_IMPL=triton
so=("$VIRTUAL_ENV"/lib/python3.11/site-packages/flash_attn_2_cuda*.so)
[[ ${#so[@]} == 1 && -f ${so[0]} ]]
export FA_SO_PATH="${so[0]}"
extra=()
capacity=1
disable_graph=true
encoder_graph=false
case "${K100_GRAPH_BENCH-0}" in
    0) ;;
    1)
        capacity=4
        disable_graph=false
        encoder_graph=true
        export PYTHONPATH="$work/src/omni:$work/src/hcu:$PYTHONPATH"
        export K100_DISABLE_RADIX=1 K100_FAST_RESAMPLE=1
        git -C "$work/src/omni" apply -R --check "$repo/patches/omni/mono-resample.patch"
        git -C "$work/src/hcu" apply -R --check "$repo/patches/hcu/prefill-replay.patch"
        case "${K500_ASR_DECODE_GRAPH-1}" in
            1) extra+=(--asr.engine.cuda_graph_backend_decode full
                      --asr.engine.cuda_graph_max_bs_decode 4) ;;
            0) extra+=(--asr.engine.disable_decode_cuda_graph true) ;;
            *) echo "K500_ASR_DECODE_GRAPH must be 0 or 1" >&2; exit 2 ;;
        esac
        extra+=(--asr.engine.cuda_graph_backend_prefill breakable
                --asr.engine.cuda_graph_max_bs_prefill 256
                --asr.factory.pre_lm_cache_size_bytes 1)
        ;;
    *) echo "K100_GRAPH_BENCH must be 0 or 1" >&2; exit 2 ;;
esac
case "${K100_SINGLE_PREFILL-0}" in
    0) ;;
    1) extra+=(--asr.engine.prefill_max_requests 1) ;;
    *) echo "K100_SINGLE_PREFILL must be 0 or 1" >&2; exit 2 ;;
esac
case "${K100_INLINE_AUDIO-0}" in
    0) ;;
    1) extra+=(--asr.factory.enable_pre_lm_encoder false) ;;
    *) echo "K100_INLINE_AUDIO must be 0 or 1" >&2; exit 2 ;;
esac
case "${K100_DISABLE_RADIX:-0}" in
    0) ;;
    1) extra+=(--asr.engine.disable_radix_cache true) ;;
    *) echo "K100_DISABLE_RADIX must be 0 or 1" >&2; exit 2 ;;
esac
model_dir="$work/downloads/model"
model_name=qwen3-asr
if [[ -n ${K500_ASR_OVERLAY:-} ]]; then
    [[ ${K100_GRAPH_BENCH-0} == 1 && -f "$K500_ASR_OVERLAY/device_probe.py" ]]
    export K100_TRACE_LAYER="$K500_ASR_OVERLAY"
    export PYTHONPATH="$K100_TRACE_LAYER:$PYTHONPATH"
    model_dir=${K500_ASR_CHECKPOINT:?set K500_ASR_CHECKPOINT to the pinned local 1.7B checkpoint}
    model_name=Qwen/Qwen3-ASR-1.7B
fi
exec "$VIRTUAL_ENV/bin/sgl-omni" serve --model-path "$model_dir" --model-name "$model_name" \
    --host 127.0.0.1 --port "${K100_PORT:-23695}" \
    --asr.engine.disable_speculative_decoding true --asr.engine.max_running_requests "$capacity" \
    --asr.engine.enable_torch_compile false --asr.engine.disable_cuda_graph "$disable_graph" \
    --asr.factory.enable_encoder_cuda_graph "$encoder_graph" --asr.factory.enable_async_decode false \
    --asr.engine.mem_fraction_static 0.25 ${extra[@]+"${extra[@]}"}
