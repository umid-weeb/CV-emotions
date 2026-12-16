#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p run90
exec .venv/bin/python -u train_full90.py 2>&1 | tee -a run90/training.log
