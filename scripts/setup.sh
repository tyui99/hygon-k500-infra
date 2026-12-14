#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
repo=$PWD
work=${K100_WORK:?set K100_WORK to an absolute private path}
[[ "$work" = /* && "$work" != / && "$work" != *:* && "$work" != *" "* ]]
mkdir -p "$work"
[[ ! -e "$work/venv" && ! -e "$work/src" ]] || { echo "Choose a fresh work directory" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH= UV_CACHE_DIR="$work/uv" UV_INDEX_URL=https://pypi.org/simple
unset VIRTUAL_ENV UV_EXTRA_INDEX_URL UV_INDEX
python3.11 scripts/doctor.py
python3.11 scripts/fetch.py "$@"
python3.11 -m venv --without-pip "$work/venv"
uv pip install --python "$work/venv/bin/python" --no-deps --reinstall -r locks/python.txt -r locks/platform-python.txt
wheels=()
while read -r sha name url; do
    if [[ "$name" == *.whl ]]; then wheels+=("$work/downloads/$name"); fi
done < locks/artifacts.txt
uv pip install --python "$work/venv/bin/python" --no-deps --no-index --reinstall "${wheels[@]}"
python3.11 scripts/torch_bridge.py
bash "$repo/scripts/prepare.sh"
touch "$work/.ready"
echo 'Prepared. Run bash scripts/smoke.sh on your idle card.'
