# Glimmer 1.5 30B on a 16 GB Mac mini

This is the text-only, selective EXL3 build. All model inference runs on Apple silicon. A DGX Spark was used once to prepare the quantized weights and separately to run full-precision controls. You can use the runtime without CUDA.

## Quick start

Use a 16 GB or larger Apple silicon Mac, Xcode Command Line Tools, [uv](https://docs.astral.sh/uv/) and about 30 GB free for setup, in addition to any archive you keep. The test machine was an M1 Mac mini running macOS 26.5.2. Close memory-heavy apps. Some tests allocated 14.20 GB in MLX alone. The process asks MLX to wire up to 11.3 GB subject to the device recommendation. There are no system-wide memory changes.

Run setup from the repository root. It installs MLX, fetches the pinned base shards, tokenizer and drafter, and downloads the [40 calibrated files](https://github.com/atbender/glimmer-1.5-16gb-mac/releases/tag/exl3-v1) from GitHub. All model files are checked against SHA-256 manifests. Interrupted downloads can resume by running the same command again.

If you already have the 40 files, set `OVERLAY_DIR` to their directory or put them in `exl/`. To use a mirror, set `OVERLAY_URL` to its HTTPS directory.

```sh
bash setup-exl.sh
.venv/bin/python exl/short.py --session
```

The model takes about 33 seconds to load on this machine. Type one independent prompt per line and use /quit to exit. The short runner uses a 2,048-token budget including the template, prompt, answer, reasoning and verification reserve. Use stdin for a multiline request.

```sh
.venv/bin/python exl/horizon.py --tokens 512 < question-and-document.txt
```

The long runner caps the combined input, output allowance and eight verification positions at 17,408. It uses the model's 39 local attention windows of 2,048 tokens and 13 global layers. Only the small drafter limits its history to the first 256 and latest 1,792 positions plus the current block, with room for rollback.

## Use Pi

Install Node 24 for this optional step. The launcher starts a private loopback chat server and uses a temporary Pi profile. It runs one request at a time and keeps one matching prefix in RAM until exit. Tool execution happens on the Pi machine. No global Pi configuration is required.

```sh
npm ci --ignore-scripts --prefix pi
.venv/bin/python pi/launch.py --demo
.venv/bin/python pi/launch.py -p 'Read pi/demo/deploy.log and identify the first failed step and error.'
```

The demo copies synthetic files to a temporary directory, enables read and write, checks the three JSON records and prints the generated Python as a string. It never executes new model output. Outside the demo, only read is enabled by default. Use --write to allow file changes. Tool permissions are not a filesystem sandbox. Use trusted tasks and an isolated account or sandbox when needed. The Pi profile uses a 16,384-token total budget with a 1,024-token generation limit. Long tool histories may hit that limit. Automatic compaction is off.

To run Pi on another computer, install the Pi dependencies there and add `--host YOUR_SSH_ALIAS --remote-dir path/to/repository` to the launcher. The remote path must be absolute or relative to the SSH user's home. The model stays on the mini and the launcher forwards localhost through SSH. Use Python 3.12 on the client.

## What fits

I used [ExLlamaV3](https://github.com/turboderp-org/exllamav3) on a DGX Spark to quantize the gate and up matrices in all 52 layers from [Meta BF16](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa). I measured the error after the feed-forward branch on eight held-out sequences. The 12 most sensitive layers keep [Honkware's four-bit EXL3 weights](https://huggingface.co/Honkware/Muse-Glimmer-1.5-30B-exl3-4.0bpw/tree/cfac489dea8a596072ff37a0a41f400597af9ffe). The other 40 use my three-bit MCG weights for those two matrices. See the [layer measurements](../results/exl/layers.json) and [selection](keep.json).

Attention and down projections stay at four bits. The average across the transformer projections is about 3.58 bits per weight before scales. The vocabulary head is six-bit. Input embeddings are read on demand from the memory-mapped BF16 table. This is a dense model. The underlying base files must stay on disk.

I wrote [Metal kernels](trellis.py) for the packed matrix products and [transforms](fuse_rot.py), and adapted the [DFlash2 drafter](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit) to three bits at load time. The short runner checks up to eight positions, including alternative branches, in one target pass. Greedy Glimmer decides what to accept. The long runner and Pi follow a single draft path. [Mia's published allocation](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-3.5bpw) inspired the selective approach.

### Optional calibration recipe

[calibrate.py](calibrate.py) is the standalone CUDA version of the fitting procedure. The original run also processed an independent evaluation panel and saved restart state. Neither is required for fitting. Run this separately from inference in a clean directory containing the original BF16 shards, their model.safetensors.index.json and tokenizer.json. The measured setup used ExLlamaV3 1.4.9, PyTorch 2.9.0a0+50eac811a6.nv25.9, tokenizers and safetensors. Point CAL_DIR at exllamav3/conversion/standard_cal_data from revision 954a8ca6e59d48c3e3462068ecf083fe9990f4dc. Run `python /path/to/exl/calibrate.py` there. The first 64 sequences of 256 tokens fit the quantizer. The last eight rank layers by relative mean squared error. The evaluation benchmark contributes to neither step.

This writes all 52 candidates, layer scores and a keep list. Custom builds can differ numerically. Use Python 3.11 or later and run `python /path/to/exl/make_overlay.py . /path/to/new-overlay` in the calibration directory. Copy the resulting 40 files, keep.json and OVERLAY.sha256 into the exl directory of a separate checkout on the mini before running setup. Keep the manifest, selection and weights from each calibration together. The distributed e00 file omits the CUDA validation vectors. The bundled checksums identify the actual measured inference tensors.

## Reproduce the data

Run these commands from the root, serially. Only the first two commands need the model.

```sh
.venv/bin/python -Bu exl/short.py --bench > new-short.jsonl
.venv/bin/python -Bu exl/measure_context.py > new-context.jsonl
python3 exl/test_wire.py
python3 results/exl/check.py
python3 results/pi/check.py
```

The tool adapter tests cover message parsing without loading weights. The last two commands check the recorded results with Python 3.10 or newer. The Pi checker verifies hashes before running the reviewed Python fixtures. Review newly generated code separately.

### Single-request measurements

Three passes over [13 short prompts](suite.json) produced identical generated-token hashes at **10.10, 10.28 and 10.27 tok/s**. Together they committed 6,204 timed tokens in 607.38 seconds, or **10.21 tok/s**. Peak MLX allocation was 13.72 GB. The runner reuses a shared template, uses low reasoning effort and caps the first five outputs at 384 tokens and the other eight at 1,024. Speed includes reasoning, formatting, stopping, rejected proposals and verification. It excludes model load and input processing through the first token. Template dates, memory pressure and prompt mix can change results.

| Input tokens | Decode tok/s | Estimated time to first token |
| ---: | ---: | ---: |
| 512 | 13.78 | 21 s |
| 2,048 | 9.59 | 1m 16s |
| 4,096 | 9.56 | 2m 28s |
| 8,192 | 8.76 | 4m 55s |
| 16,384 | 6.81 | 10m 01s |

The context sweep uses one synthetic retrieval and arithmetic task at each length. Both checks passed every time. Each first-token estimate adds the full measured shared-prefix time to the last 128 input tokens, excluding model load. The first token can be reasoning. At 16K the 154-token response took another 22.5 seconds. The sweep tests recall of one early phrase and a list of squares. It cannot establish broad long-context quality. The optional --full switch retains the entire drafter history and can cause severe swapping on 16 GB.

### What worked with Pi

**Both Pi and Glimmer on the mini.** The [all-local run](../results/pi/local-demo.json) took 37.6 seconds to load. Pi then read three synthetic CI logs and saved all three correct classifications in 118.7 seconds. With the same server loaded, it fixed a Python function in **78.0 seconds**, including tools and the final summary. The first coding request reused 992 of 1,048 input tokens from the shared prompt and tool definitions. The [reviewed output](../results/pi/local-demo.py) passed 1,000 inputs in a separate check. MLX peaked at 13.95 GB in this run. Pi and other system allocations are outside that measurement.

A [second test of the packaged launcher over SSH](../results/pi/pi-demo.json) took 111.8 seconds for the logs and 91.4 seconds for the fix. The generated function differed slightly and passed the same 1,000 inputs.

The [original recorded Pi session](../results/pi/timings.json) used a second Mac for the client and the mini for all inference. The mini already had the model loaded. Times include prompt processing and tools. The demo uses synthetic fixtures.

| Task | Wall time | Result |
| --- | ---: | --- |
| Find the failure in a deployment log | 55 s | Correct step and error |
| Classify three CI logs and write JSON | 1m 47s | 3/3 records correct |
| Fix one Python interval-merging function | 2m 01s | Reviewed fix passed 1,000/1,000 inputs afterward |

The original function passed 48 of those inputs. The independent checker tests discrete coverage, invalid intervals and input mutation. These are 1,000 cases for one function. They say little about autonomous work across a repository.

### Quality trade-off

On a separate paired panel, BF16 and this mix both scored 97/100 on ARC. With the same preceding tokens, top predictions matched at 2,003 of 2,048 positions across 16 math and 16 code continuations. Perplexity was 2.21842 for BF16 and 2.22853 for the mix. In eight targeted free-generation tasks, BF16 passed eight and the mix passed seven. It returned 168 instead of 144 on a divisibility question. This comparison uses different runtimes and small samples. See [the records](../results/exl/).

G8 and G39 use [GSM8K](https://github.com/openai/grade-school-math). H114 and H119 use [HumanEval](https://github.com/openai/human-eval). See the [third-party notices](../third-party/). This project's code is Apache-2.0. Model files remain subject to their upstream terms. The release overlay contains modified gate and up weights derived from Meta's Glimmer 1.5 30B.
