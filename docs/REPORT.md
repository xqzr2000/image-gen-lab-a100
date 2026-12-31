# A100-40GB Open-Weight Image Generation Lab: 5-Experiment Benchmark Report

Verified timings, VRAM profiles, visual checks and artifact manifests across three cached diffusers models on an NVIDIA A100-SXM4-40GB (39.49 GiB, torch 2.14.1+cu130, diffusers 0.43.0, bitsandbytes 0.51.0).

This report is the Markdown version of the HTML report we produced at the end of the lab. "We" means Russell and the AI agents who worked with him on the runs. The source data is in [`../results/`](../results/) and the executed notebook in [`../notebooks/`](../notebooks/).

| 1.07 s | 20.97x | 3.36 s | 0 |
| :---: | :---: | :---: | :---: |
| FLUX.2-klein-4B, 1024x1024, batch 1 | Qwen NF4 vs. sequential offload | Two-reference image edit | Weight files in artifact folders across 5 runs |

## Best picks by workload

### Fastest, and editing: FLUX.2-klein-4B

1.07 s text-to-image, 2.13 s single-reference edit, 3.36 s two-reference edit.

About 56.3 img/min is the ceiling at batch 2 and batch 4 (33.96 to 38.13 GiB reserved as recorded, see note 1). Native multi-reference editing keeps identity and swaps signs cleanly.

### Balanced bf16 quality: Z-Image-Turbo

3.59 to 3.61 s at the default 9 steps and CFG 0.0, 16.7 img/min.

Less VRAM than the FLUX.2-klein-4B sweep (24.80 GiB reserved at batch 1), crisp neon text from 512x512 to 1536x1024, and exact SHA-256 determinism. Never raise CFG above 0.0.

### Fast Qwen preview: Qwen-Image-2512, 4-bit NF4 + encode-once

48.445 s median for 50 steps, 14.22 / 14.97 GiB peak.

20.97x faster than sequential offload, but shows heavy high-frequency speckle grain across portraits, scenes and posters.

### Clean Qwen quality: Qwen-Image-2512, 8-bit INT8 + encode-once

188.667 to 191.551 s for 50 steps, 33.30 / 33.94 GiB peak as recorded (about 23.45 / 23.95 GiB for the INT8 pipeline alone, see note 1).

5.30x to 5.39x faster than sequential offload and 3.90x to 3.94x slower than NF4, which we attribute to `MatMul8bitLt` casting bf16 to fp16. The images are clean and the titles are better.

## Baseline suite and the Qwen latency drop

Experiment 1 (`a100_40g_suite_20261231T182614Z`) ran Z-Image-Turbo (3.58 to 3.61 s per image) and FLUX.2-klein-4B (1.07 s) on full CUDA. Qwen-Image-2512 ran out of memory under `model_cpu_offload` and fell back to `sequential_cpu_offload` (1,018.78 s mean, 1,016.09 s median, 4.15 / 5.01 GiB peak).

Encoding prompts once with `Qwen2_5_VL` and then unloading it reclaimed 15.49 GiB before the quantized DiT weights loaded on `cuda:0`.

**Qwen-Image-2512, 50-step median latency** (1024x1024, `true_cfg_scale=4.0`)

| Configuration | Median latency | Speedup vs. sequential offload |
| :--- | :---: | :---: |
| bf16, sequential CPU offload (Exp 1) | 1,016.09 s | 1x |
| INT8, VRAM-resident (Exp 3) | 190.25 s | 5.34x |
| NF4, VRAM-resident (Exp 2) | 48.45 s | 20.97x |

Experiments 2 and 3 removed the PCIe weight streaming. INT8 fixed NF4's coarse speckle and corrected the `04_infographic` title to "A100 40GB INFERENCE PIPELINE" (and "20.43B"), though small subtitle typos ("unploaded", "DNEISE") stayed. Both rendered "OPEN LATE" cleanly.

## FLUX.2-klein-4B and Z-Image-Turbo scaling ceilings

Both distilled models hit a compute-bound batch ceiling at 1024x1024 on the A100-40GB. Going from batch 1 to batch 4 barely raised throughput while reserved VRAM grew sharply.

| Model and sweep point | Config | Latency (img/min) | VRAM reserved |
| :--- | :--- | :---: | :---: |
| FLUX.2-klein-4B (Exp 2) | 512x512, 4 steps, batch 1 | 0.378 s (158.6) | 25.72 GiB* |
| FLUX.2-klein-4B (Exp 2) | 1024x1024, 4 steps, batch 1 | 1.073 s (55.9) | 29.43 GiB* |
| FLUX.2-klein-4B (Exp 2) | 1536x1024, 4 steps, batch 1 | 1.611 s (37.3) | 31.83 GiB* |
| FLUX.2-klein-4B (Exp 2) | 1024x1024, 4 steps, batch 4 | 1.066 s per image (56.3) | 38.13 GiB* |
| Z-Image-Turbo (Exp 4) | 512x512, 9 steps, CFG 0 | 1.033 s (58.1) | 20.78 GiB |
| Z-Image-Turbo (Exp 4) | 1024x1024, 9 steps, CFG 0 | 3.590 s (16.7) | 24.80 GiB |
| Z-Image-Turbo (Exp 4) | 1024x1024, 9 steps, CFG 3.5 | 7.851 s (7.6) | 27.43 GiB |
| Z-Image-Turbo (Exp 4) | 1024x1024, 9 steps, batch 4 | 3.444 s per image (17.4) | 36.44 GiB |

\* Includes about 9.99 GiB reserved that was still held from the Qwen NF4 run (note 1).

### CFG penalty on the distilled Z-Image-Turbo

Any `guidance_scale` above 0 (1.0, 2.0, 3.5) more than doubled latency (3.611 s to 7.851 to 7.878 s, 2.18x) by forcing two forward passes, and CFG 3.5 badly blurred and oversaturated the image. Keep `guidance_scale=0.0`.

All four repeated default 1024x1024 images shared the SHA-256 `732dd55a...98a8b`.

## FLUX.2-klein-4B editing and multi-reference results

Experiment 5 (`a100_40g_flux2_editing_20261231T210951Z`) loaded from cache on `cuda:0` in 57.47 s (14.94 / 14.95 GiB idle). Inspecting the call signature confirmed native multi-reference support: `list[PIL.Image.Image] | PIL.Image.Image | None`. Teardown dropped cleanly to 0.01 / 0.02 GiB (38.96 GiB free).

| Edit task | References, steps | Latency (img/min) | VRAM reserved |
| :--- | :--- | :---: | :---: |
| Edit 1: golden hour + "NOW OPEN" | 1 reference, 4 steps | 2.132 s (28.1) | 18.49 GiB |
| Edit 2: forest-green jacket + rim light | 1 reference, 4 steps | 2.130 s (28.2) | 18.49 GiB |
| Edit 3: multi-reference composition | 2 references, 4 steps | 3.362 s (17.9) | 18.49 GiB |
| Edit 1 step check | 1 reference, 2 / 8 steps | 1.256 s / 3.889 s | 18.49 GiB |

A visual check of `flux2_editing_grid.jpg` showed a crisp relight and an exact "NOW OPEN" sign swap in Edit 1, the same face and lab with the green canvas jacket in Edit 2, and natural lighting with canopy reflections in Edit 3's two-image composition. Repeated 4-step Edit 1 runs gave identical SHA-256 hashes (`51a7cc8d...c607`).

## Engineering takeaways for future runs

**DiT vs. autoregressive MoE LLM execution.** Image DiTs run fixed-step parallel denoising over spatial latents with no KV cache growth, so latency scales linearly with steps and nearly linearly with pixel count. Unlike MoE LLM decode, keeping the weights VRAM-resident dominates wall-clock speed.

**Encode-once modular pipelines and PCIe offload.** Unloading Qwen's 15.49 GiB text encoder after caching the prompt embeddings frees enough of the A100-40GB to avoid `sequential_cpu_offload`. That turns 17-minute renders into sub-minute (NF4) or about 3-minute (INT8) runs.

**Operational fixes verified in Colab.** After installing `bitsandbytes` mid-session, patch `diffusers.utils.import_utils._bitsandbytes_available` and the bitsandbytes quantizer's `bnb` reference so stale import caches do not block quantization. When IPython tracebacks pin VRAM (9.85 to 19.10 GiB after Exp 3), use Runtime, Restart session, which keeps `/content/hf_cache` on disk, rather than disconnecting the GPU.

## Artifact folders

Every run wrote its outputs to a timestamped folder with a `SHA256SUMS` manifest. No model weight files were written to any of them. The CSV and JSON files from each folder are in [`../results/`](../results/); the full-resolution images stay outside this repo.

| Experiment | Run folder | Files |
| :--- | :--- | :--- |
| Exp 1: baseline suite | `a100_40g_suite_20261231T182614Z` | 38 artifacts |
| Exp 2: Qwen NF4 + FLUX.2 sweep | `a100_40g_opt_exp_20261231T194416Z` | 20 files, 19 checksummed |
| Exp 3: Qwen INT8 | `a100_40g_qwen_int8_20261231T201324Z` | 8 files, 7 checksummed |
| Exp 4: Z-Image-Turbo sweep | `a100_40g_zimage_sweep_20261231T204847Z` | 21 files, 20 checksummed |
| Exp 5: FLUX.2 editing capstone | `a100_40g_flux2_editing_20261231T210951Z` | 10 files, 9 checksummed |

## Notes

1. **Session holdover.** Experiments 2 and 3 ran in one Colab session. After the NF4 run, about 9.85 GiB allocated (9.99 GiB reserved) stayed on the GPU, so the FLUX.2-klein-4B sweep and the INT8 run report peaks that include it. The FLUX.2-klein-4B 1024x1024 batch 1 peak (27.166 GiB allocated) minus the holdover matches the clean Exp 1 figure (17.324 GiB). Latency figures are not affected. Experiments 4 and 5 started clean after a session restart.
2. **Rounding.** Speedups use medians unless stated. NF4's mean of 48.487 s is 21.01x faster than the baseline mean of 1,018.78 s.
