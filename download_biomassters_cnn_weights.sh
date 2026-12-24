#!/usr/bin/env bash
# Download the pinned upstream timm ImageNet checkpoints with visible progress.
set -euo pipefail
OUT="$HOME/tessera-test/data/pretrained_cnn_01"
if [[ -e "$OUT" || -L "$OUT" ]]; then echo "Refusing to overwrite $OUT" >&2; exit 1; fi
command -v aria2c >/dev/null
mkdir "$OUT"
fetch() {
  local name=$1 sha=$2 url=$3
  echo "Downloading $name (progress and SHA-256 verification)"
  aria2c --allow-overwrite=false --auto-file-renaming=false --file-allocation=none \
    --summary-interval=2 --console-log-level=notice --max-tries=5 --retry-wait=5 --split=4 --max-connection-per-server=4 \
    "--checksum=sha-256=$sha" --dir "$OUT" --out "$name" "$url"
  echo "$sha  $OUT/$name" | sha256sum --check
}
fetch convnext_xlarge.safetensors e4bc40be9fa94477e6c560ad823627e531a81985166920c7062baf1e00649aef https://huggingface.co/timm/convnext_xlarge.fb_in22k_ft_in1k/resolve/dafcdc3610d5ee0edf24d113cfcf3617513c3094/model.safetensors
fetch resnet50_a1.safetensors 773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb https://huggingface.co/timm/resnet50.a1_in1k/resolve/93271f4677dbf7b4d7f7e7d9d7811bd66c327e56/model.safetensors
