# Muse Glimmer 1.5 30B on a 16 GB M1 Mac mini

**10.51 tokens/s with DFlash2, up from 4.56 tokens/s on the same mixed-precision model.** Both runs generated identical token sequences across five short prompts. All inference ran locally on the mini.

![Single-stream decode speed on a 16 GB M1 Mac mini, 4.56 tok/s baseline and 10.51 tok/s with DFlash2](glimmer.png)

This is a small **text-only** experiment. No image or video support. The 2,048-token context includes the prompt, reasoning, answer and space for verification. The result covers one short benchmark, not general performance or a quality guarantee.

## Run it

Tested with macOS 26.5.2, Apple M1, 16 GB unified memory, Python 3.12.13 and MLX 0.33.0. Install [uv](https://docs.astral.sh/uv/) and the Xcode Command Line Tools first. Allow about 35 GB of free disk space. The setup script downloads about 17.6 GB of model files from Hugging Face, checks their SHA-256 digests and builds the mixed-precision weights locally.

```sh
git clone https://github.com/atbender/glimmer-1.5-16gb-mac.git
cd glimmer-1.5-16gb-mac
bash setup.sh
.venv/bin/python race.py --prefix --pretty "Why is the sky blue? Explain in two sentences."
```

Close memory-heavy apps first. Peak MLX allocation was **13.40 GB**, above the recommended GPU working set on this Mac. The runner asks MLX to keep up to 11.78 GB resident for this process. No sudo or system setting changes. Keep the original GGUF in place because input embeddings are read from it. A separate launch loads the model again, which took about 8–9 seconds with the draft model.

Use `--size 1` for the baseline, `--tokens 512` to increase the 192-token default, or `--direct` to start in the final answer channel. Direct mode changes the prompt and was excluded from the paired measurements. The optional `--prefix` stores a fixed 128-token system prefix from an empty template on disk. It does not cache user messages.

## What fit into 16 GB

1. Keep the four-bit attention and output codes from [Meta's INT4 GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) with FP16 scales and biases. Read only the requested embedding rows.
2. Convert feed-forward matrices to three bits. [The packer](pack.cpp) tries mappings of the original 16 levels into eight, then fits each group's scale and offset by least squares. Gate and up projections use groups of 128, down projections use 64.
3. Share the target embedding and output weights with the [MLX DFlash2 drafter](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit). Quantize draft convolution projections to four bits and memory-map the two selector tables. The [draft pass](dflash.py) reads only the candidate rows it needs.
4. Verify up to seven guesses plus one confirmed token in a single target pass. At the first mismatch, use the target's prediction and discard the unconfirmed cache entries. The [runner](race.py) committed 376 decode steps in 79 passes in the paired test.

The first run without explicit memory residency stalled under memory pressure. This is a tight fit. The point of this project is the combination on a small M1. [Meta's DFlash2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [MLX-VLM support](https://pypi.org/project/mlx-vlm/0.8.5/) already exist.

## Measurements

One greedy stream at low reasoning effort, one attempt per prompt, same order, fresh conversation cache. Both columns below exclude prefix reuse. The times include prompt processing but exclude loading.

| Task | Generated tokens | Baseline tok/s | DFlash2 tok/s | Seconds to finish |
| --- | ---: | ---: | ---: | ---: |
| Return ORBIT | 28 | 4.58 | 13.81 | 12.5 → 7.3 |
| 17 × 19 | 48 | 4.54 | 10.18 | 15.6 → 9.9 |
| Explain the sky | 157 | 4.56 | 8.87 | 39.5 → 22.9 |
| JSON for Tokyo | 72 | 4.57 | 10.49 | 20.8 → 12.1 |
| Python deduplication | 76 | 4.57 | 15.51 | 21.7 → 10.1 |
| **Pooled** | **381** | **4.56** | **10.51** | **110.1 → 62.2** |

Rates divide all tokens after the first in each request by total decode time, including reasoning, formatting, stop tokens, rejected drafts and verification. The five first tokens are included in prompt processing. The recorded sequence digests cover all generated IDs. Batched floating-point operations can change decisions on other inputs.

With [template reuse](prefix.py), time to first generated token fell from about 5.3 s to 1.8 s on cache hits. That token can be part of reasoning. The separate [cached run](results/warm.jsonl) took 49.45 s total for the five requests.

**Where it struggles.** A separate request for a roughly 180-word explanation of speculative decoding failed to deliver a usable answer at both 512 and 1,024 generated tokens. The latter ran at 8.35 tok/s. Direct mode completed in 275 tokens at 5.64 tok/s. Those runs are outside the five paired tests.

**Quantization cost.** Both speed runs use the same compressed target. A separate [160-position diagnostic](results/compare.log) matched 144 top predictions against a four-bit reference and measured 3.1% higher perplexity. This small check cannot establish task-level equivalence to the original model.

## Verify

Inspect the [raw logs](results/) or run the public checks with only Python. The checker compares sequence digests and checks the recorded Python solution against 500 lists using a known source fixture. It never executes code from the logs.

```sh
python3 results.py
# After setup, reproduce the prompts and timings locally
bash test.sh 1 single.jsonl
bash test.sh 8 multi.jsonl
bash warm.sh 8 warm.jsonl
python3 results.py .
# Optional four-bit comparison
.venv/bin/python compare.py
```

If generation changes, inspect the new answers manually. Timing varies with load and memory pressure. The template includes the current date.

## Credits and license

Built using [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX-VLM](https://github.com/Blaizzy/mlx-vlm), [llama.cpp](https://github.com/ggml-org/llama.cpp) and [seudonym's Glimmer configuration and tokenizer](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit). See [setup.sh](setup.sh) for pinned sources and checksums. Apache-2.0 applies to this project's code. No model weights are included. Upstream artifacts retain their own terms. See [third-party notices](third-party/).
