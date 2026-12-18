#!/bin/bash
# Package the Cohere runtime without a dependency on the user's Python.
set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$SCRIPTS/../VoiceFlowApp/build/cohere-cache"
ENV_DIR="$CACHE/venv"
DEST="$CACHE/dist/cohere-daemon"
REQUIREMENTS=("pyinstaller==6.20.0" "mlx==0.32.5" "mlx-audio==0.6.12" "transformers==5.27.1" "huggingface-hub==2.7.0" "hf-xet==1.8.2")
KEY="$(shasum -a 256 "$SCRIPTS/build-cohere-daemon.sh" "$SCRIPTS/cohere_asr_daemon.py" "$SCRIPTS/parakeet_asr_daemon.py")"
if [[ -x "$DEST/cohere-daemon" && -f "$CACHE/cache-key" && "$(cat "$CACHE/cache-key")" == "$KEY" ]]; then
    exit 0
fi

mkdir -p "$CACHE"
uv venv --clear --python 3.12 "$ENV_DIR"
uv pip install --python "$ENV_DIR/bin/python" "${REQUIREMENTS[@]}"
"$ENV_DIR/bin/python" -m PyInstaller \
    --noconfirm --onedir --name cohere-daemon \
    --collect-all mlx --collect-all hf_xet \
    --collect-all mlx_audio.stt.models.cohere_asr_v2 \
    --collect-all mlx_audio.stt.models.cohere_asr \
    --collect-all mlx_audio.stt.models.base \
    --recursive-copy-metadata transformers \
    --copy-metadata mlx-audio \
    --distpath "$CACHE/dist" --workpath "$CACHE/work" --specpath "$CACHE" \
    "$SCRIPTS/cohere_asr_daemon.py"
printf '%s\n' "$KEY" > "$CACHE/cache-key"
