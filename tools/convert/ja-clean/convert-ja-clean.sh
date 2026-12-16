#!/usr/bin/env bash
# Fork-only recipe. Run from the Basalt checkout with a dedicated work directory.
set -euo pipefail
work=${1:?usage: bash convert-ja-clean.sh WORK_DIR}
converter=tools/convert/convert.py
test -f "$converter"
test -s "$work/bf16/model.safetensors.index.json"
test -s "$work/dflash2/model.safetensors"
mkdir -p "$work/release"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u "$converter" --checkpoint "$work/bf16" --drafter "$work/dflash2" \
    --name Qwen4-35B-A3B-ja-clean-NVFP4 --dense-i8 only --head-i8 \
    --ple-q iq4_nl --expert-device cuda --expert-batch 8 --workers 6 \
    --out "$work/base.basalt"
python -u "$converter" --splice "$work/base.basalt" --checkpoint "$work/bf16" \
    --hc-fp8 --out "$work/hc.basalt"
python -u "$converter" --splice "$work/hc.basalt" --one-copy \
    --out "$work/release/Qwen4-35B-A3B-ja-clean-NVFP4.basalt"
python tools/convert/ja-clean/single_file_v2.py "$work/release/Qwen4-35B-A3B-ja-clean-NVFP4.basalt"
mv -n "$work/release/Qwen4-35B-A3B-ja-clean-NVFP4.v3-header" "$work/original.v3-header"
