#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Apple silicon required"; exit 1; }
command -v uv >/dev/null
OVERLAY_URL=${OVERLAY_URL:-https://github.com/atbender/glimmer-1.5-16gb-mac/releases/download/exl3-v1}
[[ -d .venv ]] || uv venv --no-project --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
fetch() {
  local path=$1 sha=$2 url=$3
  if [[ -f "$path" ]]; then
    echo "$sha  $path" | shasum -a 256 -c -
  else
    if [[ ! -f "$path.part" ]] || ! echo "$sha  $path.part" | shasum -a 256 -c - >/dev/null 2>&1; then
      curl -fL --retry 3 -C - -o "$path.part" "$url"
      if ! echo "$sha  $path.part" | shasum -a 256 -c -; then
        echo "Checksum mismatch. Remove $path.part before retrying." >&2
        exit 1
      fi
    fi
    mv "$path.part" "$path"
  fi
}
mkdir -p draft
aux=https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit/resolve/0274a13d3efb8a46421dc897f7f57963e3d5d302
fetch config.json fa121cf88fe889b8dc44084063ba0437f71f6489fbd606b0113c002e691b28ec "$aux/config.json"
fetch tokenizer.json c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d "$aux/tokenizer.json"
fetch tokenizer_config.json 69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f "$aux/tokenizer_config.json"
fetch chat_template.jinja ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3 "$aux/chat_template.jinja"
fetch generation_config.json 2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9 "$aux/generation_config.json"
fetch draft/model.safetensors d2093dd69a3d4150b9b879321303320604ec0844db907b2812658c35f7fd382e https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit/resolve/a28f491f04071f46ace1efcdf8a3b0b410b035ad/model.safetensors

base=https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw/resolve/cfac489dea8a596072ff37a0a41f400597af9ffe
while read -r sha file; do
  fetch "exl/$file" "$sha" "$base/$file"
done < exl/SHASUMS

while read -r sha file; do
  if [[ ! -f "exl/$file" && -n "${OVERLAY_DIR:-}" ]]; then
    cp "$OVERLAY_DIR/$file" "exl/$file.part"
    echo "$sha  exl/$file.part" | shasum -a 256 -c -
    mv "exl/$file.part" "exl/$file"
  else
    fetch "exl/$file" "$sha" "$OVERLAY_URL/$file"
  fi
done < exl/OVERLAY.sha256
echo 'Ready. Try .venv/bin/python exl/short.py --session'
