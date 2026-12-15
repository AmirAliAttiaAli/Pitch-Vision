#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/Model"
MODEL_PATH="$MODEL_DIR/football_pitch_detection.pt"

mkdir -p "$MODEL_DIR"

if [[ -f "$MODEL_PATH" ]]; then
    echo "Pitch model already exists: $MODEL_PATH"
    exit 0
fi

if ! command -v gdown >/dev/null 2>&1; then
    echo "gdown is not installed. Install it with: python -m pip install gdown" >&2
    exit 1
fi

gdown "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf" -O "$MODEL_PATH"

test -s "$MODEL_PATH"
echo "Downloaded pitch-keypoint model to: $MODEL_PATH"
