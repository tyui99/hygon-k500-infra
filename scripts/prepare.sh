#!/usr/bin/env bash
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/.." && pwd)
work=${K100_WORK:?set K100_WORK to an empty private directory}
[[ "$work" = /* && "$work" != / && "$work" != *:* && "$work" != *" "* ]]
cd "$work"
site="$work/venv/lib/python3.11/site-packages"
[[ -d "$site/sglang" && -d "$site/triton" && ! -e src ]]
mkdir src
unpack() {
    mkdir -p "src/$2"
    tar xzf "downloads/$1.tgz" --no-same-owner --strip-components=1 -C "src/$2"
}
unpack omni omni
unpack adapter-das adapter
unpack sglang-plugin-das hcu
unpack ta audio
unpack aiter-das aiter
unpack Moe aiter/3rdparty/moe_c
unpack composable_kernel-das aiter/3rdparty/composable_kernel
apply_patch() {
    printf 'Applying %s\n' "$2"
    git -C "$1" apply --check -p"${3:-1}" "$repo/patches/$2.patch"
    git -C "$1" apply -p"${3:-1}" "$repo/patches/$2.patch"
}
apply_patch src/omni omni/load-plugins
apply_patch src/omni omni/lazy-nemotron
apply_patch src/hcu hcu/lightop
apply_patch src/hcu hcu/hcu-qwen3-srt
apply_patch src/hcu hcu/srt1
if [[ ${K100_GRAPH_BENCH-0} == 1 ]]; then
    apply_patch src/omni omni/mono-resample
    apply_patch src/hcu hcu/prefill-replay
fi
apply_patch "$site" srt/dual-gemm-hip 2
apply_patch "$site" srt/small-copy-hip 2
apply_patch "$site" triton/gcvm17-gep
export PYTHONNOUSERSITE=1 PYTHONPATH=
uv pip install --python "$work/venv/bin/python" --no-deps -e src/omni -e src/hcu
echo "b81f2f54222ff93c6a12000b2a98056543478af77b4d0772d78419f3095f7f7b  src/omni/tests/data/query_to_cars.wav" | sha256sum -c -
