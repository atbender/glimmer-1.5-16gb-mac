#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Apple silicon required"; exit 1; }
command -v uv >/dev/null
command -v clang++ >/dev/null
[[ -d .venv ]] || uv venv --no-project --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
clang++ -std=c++17 -O3 -mcpu=apple-m1 -dynamiclib pack.cpp -o pack.dylib
fetch() {
  local path=$1 sha=$2 url=$3
  if [[ -f "$path" ]]; then
    echo "$sha  $path" | shasum -a 256 -c -
  else
    curl -fL --retry 3 -C - -o "$path.part" "$url"
    echo "$sha  $path.part" | shasum -a 256 -c -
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
fetch glimmer.gguf ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91 https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
fetch draft/model.safetensors d2093dd69a3d4150b9b879321303320604ec0844db907b2812658c35f7fd382e https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit/resolve/a28f491f04071f46ace1efcdf8a3b0b410b035ad/model.safetensors
.venv/bin/python manifest.py
.venv/bin/python convert.py
