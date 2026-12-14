#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH= PYTHONNOUSERSITE=1
python3.11 scripts/doctor.py
exec python3.11 scripts/smoke.py "$@"
