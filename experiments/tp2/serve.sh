#!/usr/bin/env bash
# Launch one text-output MiniCPM-o server in an already adapted runtime.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo 'Usage: serve.sh TP_SIZE PHYSICAL_CARD_IDS PORT MAX_REQUESTS' >&2
    exit 2
fi
tp=$1
cards=$2
port=$3
capacity=$4
: "${K500_MODEL_DIR:?Set the public checkpoint directory}"
test -f "$K500_MODEL_DIR/config.json"
if [[ ! "$port" =~ ^[0-9]+$ || ! "$capacity" =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid port or capacity" >&2
    exit 2
fi
if [[ "$tp" == 1 && "$cards" =~ ^[0-9]+$ ]]; then
    placement=(--thinker.tp_size 1 --thinker.gpu 0)
elif [[ "$tp" == 2 && "$cards" =~ ^[0-9]+,[0-9]+$ && "${cards%,*}" != "${cards#*,}" ]]; then
    placement=(--thinker.tp_size 2 --thinker.gpu '[0,1]' --thinker.engine.disable_custom_all_reduce true)
else
    echo "TP size and physical card list do not match" >&2
    exit 2
fi
export HIP_VISIBLE_DEVICES="$cards" CUDA_VISIBLE_DEVICES="$cards"
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=false
backend=${K500_DECODE_GRAPH:-full}
case "$backend" in
    full) disable_graph=false ;;
    disabled) disable_graph=true ;;
    *) echo "Expected full or disabled Decode graph backend" >&2; exit 2 ;;
esac
exec "${K500_OMNI_BIN:-sgl-omni}" serve --model-path "$K500_MODEL_DIR" \
    --model-name minicpm-o --host 127.0.0.1 --port "$port" --text-only \
    --thinker.process thinker "${placement[@]}" \
    --preprocessing.gpu_memory_fraction 0.02 --audio_encoder.gpu_memory_fraction 0.12 \
    --image_encoder.gpu_memory_fraction 0.12 --thinker.gpu_memory_fraction 0.60 \
    --thinker.engine.max_running_requests "$capacity" --thinker.engine.mem_fraction_static 0.48 \
    --thinker.engine.disable_cuda_graph "$disable_graph" --thinker.engine.cuda_graph_backend_decode "$backend" \
    --thinker.engine.cuda_graph_max_bs_decode "$capacity" --thinker.engine.cuda_graph_backend_prefill disabled \
    --thinker.factory.enable_async_decode true --thinker.engine.disable_radix_cache true
