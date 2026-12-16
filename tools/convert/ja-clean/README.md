# Qwen4-35B-A3B-ja-clean on Basalt

This fork's recipe targets the single-file reader in Basalt v0.7.3. The converter
is from `jesdga95/basalt@983aae9f7929d77816b7b22e1a0cff421836221e`. Run from the
root of this checkout. Use an empty work directory with at least 240 GB free
on the machine used for conversion. The intermediate packs can be discarded
after verifying the final output. Use local NVMe for inference because PLE
reads rows from storage during generation.

## Inputs and build

Use Python 3.12, NumPy 2.5.3 and PyTorch 2.9.1 with CUDA 12.8 support in a
dedicated environment. Install the dependencies pinned in the Basalt v0.7.3
Linux release's requirements.txt and make the Hugging Face CLI available.

```bash
work=/path/to/empty/work
hf download satost112/Qwen4-35B-A3B-ja-clean --revision d5e2377554931fe176acede04299d147dbb3fc18 --local-dir "$work/bf16"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir "$work/dflash2"
bash tools/convert/ja-clean/convert-ja-clean.sh "$work"
```

The script runs Basalt's converter three times. The first invocation rounds
BF16 routed experts to NVFP4 without expert statistics or GPTQ, keeps dense
projections and the output head in int8, and quantizes PLE as IQ4_NL.
The checkpoint supplies the MTP and vision tensors automatically. The
`--drafter` input supplies DFlash 2. The next invocations add FP8
hyper-connections and eliminate redundant copies. The converter ships a
24,000-token MTP candidate list. The reference NVFP4 pack has 106,056.

The final step uses Basalt's header builder to write the legacy v2 header
for a single v3 file with v2 metadata. It saves the original header outside
the release directory. The section offsets, payloads and hashes stay intact.
Check that both readers accept the result and verify each section against
the SHA-256 in its directory before distributing. The final file is
`release/Qwen4-35B-A3B-ja-clean-NVFP4.basalt`.

## Attribution

The model derives from [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B)
through [SkillBridge's Japanese adaptation](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean).
The [DFlash 2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
is from RadixArk. Include the Apache-2.0 license and the source NOTICE with
the converted weights. This directory contains no model weights.
