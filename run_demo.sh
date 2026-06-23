#!/usr/bin/env bash
set -euo pipefail
python -m pip install -e .
msf-train --config configs/demo.yaml
