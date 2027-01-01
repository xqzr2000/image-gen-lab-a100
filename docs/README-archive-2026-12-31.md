> **Archived.** This was the main README until December 31, 2026. It keeps the full benchmark tables, pinned model revisions and Colab notes. Only the links were updated for the new folder. The current README is [here](../README.md).

# A100-40GB Open-Weight Image Generation Lab

Five benchmark experiments with three open-weight Diffusion Transformer (DiT) image pipelines on a single **NVIDIA A100-SXM4-40GB** in Google Colab: a baseline suite, removing sequential CPU offload with encode-once prompts plus quantization, resolution, step, CFG and batch sweeps, and native multi-reference image editing.

This is Russell's first image generation project. In this repo, "we" means Russell and the AI agents who worked with him on the runs: Russell chose the goals, the models and the GPU budget, and the agents ran and logged the experiments in Colab.

The full write-up is in [docs/REPORT.md](REPORT.md). The executed notebook, with all its outputs, is in [notebooks/](../notebooks/).

## Headline results

| Result | Value | Where |
| :--- | :---: | :--- |
| FLUX.2-klein-4B text-to-image, 1024x1024, 4 steps | **1.07 s** mean (56.17 img/min) | Exp 1 |
| Qwen-Image-2512, NF4 + encode-once vs. sequential CPU offload | **20.97x faster** (1,016.09 s to 48.445 s median) | Exp 1 vs. Exp 2 |
| Qwen-Image-2512, INT8 + encode-once vs. sequential CPU offload | **5.34x faster** (190.251 s median) | Exp 1 vs. Exp 3 |
| Z-Image-Turbo, 1024x1024, 9 steps, CFG 0.0 | **3.59 s** mean (16.70 img/min) | Exp 1 |
| FLUX.2-klein-4B two-reference edit, 1024x1024, 4 steps | **3.362 s** | Exp 5 |
| Model weights written to the artifact folders | **0** across all 5 runs | All |

## Visual showcase

**FLUX.2-klein-4B editing (Exp 5).** Golden hour relight with a sign swap, a wardrobe change that keeps identity, and a two-image composition.

![FLUX.2-klein-4B editing grid](../assets/flux2_editing_grid.jpg)

**Qwen-Image-2512, NF4 vs. INT8 (Exp 2 and Exp 3).** NF4 is about 4x faster but adds heavy speckle grain. INT8 removes the grain and fixes the poster headline.

![Qwen NF4 vs INT8](../assets/qwen_nf4_vs_int8.jpg)

**Qwen-Image-2512 latency before and after (Exp 1 to Exp 2).**

![Qwen before and after](../assets/qwen_before_after.png)

**Baseline suite comparison (Exp 1).**

![Suite comparison chart](../assets/suite_comparison_chart.png)

**Baseline galleries (Exp 1), 1024x1024.**

| Z-Image-Turbo (9 steps) | FLUX.2-klein-4B (4 steps) |
| :---: | :---: |
| ![Z-Image-Turbo gallery](../assets/z_image_turbo_gallery_grid.jpg) | ![FLUX.2-klein-4B gallery](../assets/flux2_klein_4b_gallery_grid.jpg) |

![Qwen-Image-2512 gallery](../assets/qwen_image_2512_gallery_grid.jpg)

**Scaling sweeps (Exp 2 and Exp 4).**

![FLUX.2-klein-4B scaling chart](../assets/flux2_scaling_chart.png)

![Z-Image-Turbo scaling chart](../assets/zimage_scaling_chart.png)

![Z-Image-Turbo sweep grid](../assets/zimage_sweep_grid.jpg)

## Best picks by workload

- **Fastest, and editing: FLUX.2-klein-4B.** 1.07 s text-to-image, 2.13 s single-reference edit, 3.36 s two-reference edit, about 56 img/min at 1024x1024.
- **Balanced bf16 quality: Z-Image-Turbo.** 3.59 to 3.61 s at the default 9 steps and CFG 0.0, legible text from 512x512 to 1536x1024, and bit-identical repeat outputs. Keep CFG at 0.0.
- **Fast Qwen preview: Qwen-Image-2512 NF4 + encode-once.** 48.445 s median for 50 steps at 14.22 / 14.97 GiB peak, with visible speckle grain.
- **Clean Qwen quality: Qwen-Image-2512 INT8 + encode-once.** 188.667 to 191.551 s for 50 steps, with clean images and a corrected headline.

## Experiments

All runs: 1024x1024 unless noted, bf16 compute, NVIDIA A100-SXM4-40GB (39.49 GiB). VRAM is shown as peak allocated / peak reserved in GiB. Raw numbers are in [results/](../results/).

### Experiment 1: baseline suite (`a100_40g_suite_20261231T182614Z`)

| Model | Offload | Steps | CFG | Load (s) | Images | Mean (s) | Median (s) | img/min | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Z-Image-Turbo | none (full CUDA) | 9 | 0.0 | 8.764 | 7 | 3.59 | 3.60 | 16.70 | 21.67 / 24.46 |
| FLUX.2-klein-4B | none (full CUDA) | 4 | 1.0 | 52.218 | 8 | 1.07 | 1.07 | 56.17 | 17.33 / 19.58 |
| Qwen-Image-2512 | sequential_cpu_offload | 50 | 4.0 (true CFG) | 159.479 | 3 | 1,018.78 | 1,016.09 | 0.06 | 4.15 / 5.01 |

Qwen-Image-2512 did not fit with `model_cpu_offload` (OOM), so the suite fell back to `sequential_cpu_offload`, which streams weights over PCIe every step. Its three prompts took 1,032.03 s, 1,008.23 s and 1,016.09 s. The FLUX.2-klein-4B count includes one img2img probe (2.149 s).

### Experiment 2: Qwen NF4 + FLUX.2 scaling (`a100_40g_opt_exp_20261231T194416Z`)

**Qwen-Image-2512, 4-bit NF4 (double quant, bf16 compute), encode-once, VRAM-resident.** We loaded only the `Qwen2_5_VL` text encoder (54.21 s, 15.51 / 15.71 GiB), encoded the three prompts and the negative prompt once (0.16 s), and unloaded it, which reclaimed 15.49 GiB. The NF4 DiT and VAE then loaded on `cuda:0` in 58.18 s (10.08 / 10.10 GiB idle).

| Run | Steps | Latency (s) | Mean s/step | vs. own Exp 1 baseline | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 04_infographic_probe20 | 20 | 19.598 | 0.970 | n/a | 14.220 / 14.967 |
| 04_infographic | 50 | 48.590 | 0.968 | 21.24x | 14.220 / 14.967 |
| 01_photorealistic_portrait | 50 | 48.445 | 0.965 | 20.81x | 14.218 / 14.967 |
| 05_complex_scene | 50 | 48.426 | 0.965 | 20.98x | 14.218 / 14.967 |

Median 48.445 s is 20.97x faster than the 1,016.09 s baseline median. Mean 48.487 s is 21.01x faster than the 1,018.78 s baseline mean.

**FLUX.2-klein-4B scaling sweep (bf16, full CUDA, loaded in 54.98 s).**

| Axis | Resolution | Steps | Batch | Total (s) | Per image (s) | img/min | Peak VRAM (recorded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Resolution | 512x512 | 4 | 1 | 0.3783 | 0.3783 | 158.61 | 25.382 / 25.717 |
| Resolution | 768x768 | 4 | 1 | 0.6563 | 0.6563 | 91.43 | 26.126 / 27.299 |
| Resolution | 1024x1024 | 4 | 1 | 1.0733 | 1.0733 | 55.90 | 27.166 / 29.432 |
| Resolution | 1536x1024 | 4 | 1 | 1.6108 | 1.6108 | 37.25 | 28.357 / 31.834 |
| Steps | 1024x1024 | 2 | 1 | 0.6678 | 0.6678 | 89.84 | 27.166 / 29.432 |
| Steps | 1024x1024 | 4 | 1 | 1.0910 | 1.0910 | 54.99 | 27.166 / 29.432 |
| Steps | 1024x1024 | 8 | 1 | 1.8926 | 1.8926 | 31.70 | 27.166 / 29.432 |
| Steps | 1024x1024 | 12 | 1 | 2.7114 | 2.7114 | 22.13 | 27.166 / 29.432 |
| Batch | 1024x1024 | 4 | 1 | 1.0763 | 1.0763 | 55.75 | 27.166 / 29.432 |
| Batch | 1024x1024 | 4 | 2 | 2.1291 | 1.0645 | 56.36 | 28.802 / 33.959 |
| Batch | 1024x1024 | 4 | 4 | 4.2625 | 1.0656 | 56.31 | 32.824 / 38.127 |

The recorded VRAM in this sweep includes about 9.85 GiB allocated (9.99 GiB reserved) still held from the Qwen NF4 run in the same session. See [Notes on the numbers](#notes-on-the-numbers).

### Experiment 3: Qwen INT8 (`a100_40g_qwen_int8_20261231T201324Z`)

Same encode-once flow with 8-bit INT8 weights. The text encoder loaded in 50.74 s and unloading it reclaimed 15.50 GiB. The INT8 DiT and VAE loaded in 133.73 s.

| Run | Steps | Latency (s) | Mean s/step | vs. sequential offload | Slower than NF4 by | Peak VRAM (recorded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 04_infographic_probe20 | 20 | 76.670 | 3.824 | n/a | n/a | 33.302 / 33.943 |
| 04_infographic | 50 | 191.551 | 3.827 | 5.39x | 3.94x | 33.302 / 33.943 |
| 01_photorealistic_portrait | 50 | 190.251 | 3.801 | 5.30x | 3.93x | 33.301 / 33.943 |
| 05_complex_scene | 50 | 188.667 | 3.770 | 5.39x | 3.90x | 33.301 / 33.943 |

This run started with 9.85 / 9.99 GiB already held from Experiment 2, so the INT8 pipeline's own peak is about 23.45 / 23.95 GiB. After the run the session held 19.10 / 28.81 GiB, and we used Runtime, Restart session before Experiment 4.

Visually, INT8 removed NF4's coarse speckle grain on all three prompts and fixed the poster headline ("A130 40GB INFERENCE PIRELINE" became "A100 40GB INFERENCE PIPELINE", and "23.43B" became "20.43B"). Some small subtitle typos stayed, such as "unploaded" and "DNEISE". Both versions rendered "OPEN LATE" legibly.

### Experiment 4: Z-Image-Turbo sweep (`a100_40g_zimage_sweep_20261231T204847Z`)

Clean start after the restart (0.00 / 0.00 GiB, 39.08 GiB free). Loaded from cache in 38.07 s (19.28 / 19.52 GiB idle). Prompt `05_complex_scene`, seed 44, bf16.

| Axis | Resolution | Steps | CFG | Batch | Total (s) | Per image (s) | img/min | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Resolution | 512x512 | 9 | 0.0 | 1 | 1.0326 | 1.0326 | 58.11 | 19.885 / 20.779 |
| Resolution | 768x768 | 9 | 0.0 | 1 | 2.0795 | 2.0795 | 28.85 | 20.628 / 22.551 |
| Resolution | 1024x1024 | 9 | 0.0 | 1 | 3.5898 | 3.5898 | 16.71 | 21.668 / 24.805 |
| Resolution | 1536x1024 | 9 | 0.0 | 1 | 5.4433 | 5.4433 | 11.02 | 22.857 / 27.434 |
| Steps | 1024x1024 | 4 | 0.0 | 1 | 1.7370 | 1.7370 | 34.54 | 21.668 / 27.434 |
| Steps | 1024x1024 | 6 | 0.0 | 1 | 2.4856 | 2.4856 | 24.14 | 21.668 / 27.434 |
| Steps | 1024x1024 | 9 | 0.0 | 1 | 3.6003 | 3.6003 | 16.67 | 21.668 / 27.434 |
| Steps | 1024x1024 | 12 | 0.0 | 1 | 4.7247 | 4.7247 | 12.70 | 21.668 / 27.434 |
| Steps | 1024x1024 | 16 | 0.0 | 1 | 6.2234 | 6.2234 | 9.64 | 21.668 / 27.434 |
| CFG | 1024x1024 | 9 | 0.0 | 1 | 3.6114 | 3.6114 | 16.61 | 21.668 / 27.434 |
| CFG | 1024x1024 | 9 | 1.0 | 1 | 7.8651 | 7.8651 | 7.63 | 21.673 / 27.434 |
| CFG | 1024x1024 | 9 | 2.0 | 1 | 7.8776 | 7.8776 | 7.62 | 21.673 / 27.434 |
| CFG | 1024x1024 | 9 | 3.5 | 1 | 7.8512 | 7.8512 | 7.64 | 21.673 / 27.434 |
| Batch | 1024x1024 | 9 | 0.0 | 1 | 3.6067 | 3.6067 | 16.64 | 21.668 / 27.434 |
| Batch | 1024x1024 | 9 | 0.0 | 2 | 7.0191 | 3.5096 | 17.10 | 23.295 / 28.936 |
| Batch | 1024x1024 | 9 | 0.0 | 4 | 13.7776 | 3.4444 | 17.42 | 27.301 / 36.439 |

All four repeated 1024x1024, 9-step, CFG 0, batch 1 images have the same SHA-256 (`732dd55a49d84f7dcc68a48a890d5b578cead59c9d53b7d9351fb8877ba98a8b`). "OPEN LATE" stayed legible at every resolution and step count. Any CFG above 0 made each image 2.17x to 2.18x slower and, at CFG 3.5, blurred and oversaturated the image.

### Experiment 5: FLUX.2-klein-4B editing (`a100_40g_flux2_editing_20261231T210951Z`)

Clean start (0.01 / 0.02 GiB). Loaded in 57.47 s (14.94 / 14.95 GiB idle). `Flux2KleinPipeline.__call__` accepts `image: list[PIL.Image.Image] | PIL.Image.Image | None`, so two-reference editing ran natively with no fallback.

| Task | References | Steps | Latency (s) | img/min | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| edit1_scene_golden_hour | 1 | 4 | 2.1319 | 28.14 | 17.329 / 18.486 |
| edit2_portrait_wardrobe | 1 | 4 | 2.1303 | 28.17 | 17.329 / 18.486 |
| edit3_multiref_compose | 2 | 4 | 3.3620 | 17.85 | 17.331 / 18.486 |
| edit1_step_sweep | 1 | 2 | 1.2558 | 47.78 | 17.329 / 18.486 |
| edit1_step_sweep | 1 | 4 | 2.1343 | 28.11 | 17.329 / 18.486 |
| edit1_step_sweep | 1 | 8 | 3.8886 | 15.43 | 17.329 / 18.486 |

The two 4-step Edit 1 images have the same SHA-256 (`51a7cc8d6cf65a1f47fd19cf0534da0decd3fb0d00876bb547ee11a951b9c607`). Edit 1 relit the rainy twilight scene to golden hour and swapped "OPEN LATE" for "NOW OPEN". Edit 2 kept the person and the lab and changed the sweater to a forest-green canvas jacket with rim light. Edit 3 placed the person from the portrait into the street scene, holding a clear umbrella, with matching light.

## Engineering takeaways

1. **Sequential CPU offload is a cliff.** Streaming Qwen-Image-2512 over PCIe took 1,016.09 s median per image. Keeping NF4 weights on the GPU took 48.445 s, 20.97x faster.
2. **Encode once, then unload the text encoder.** Loading `Qwen2_5_VL` alone, caching the prompt embeddings, and unloading it freed 15.49 GiB, which is what let the quantized DiT stay on a 40 GiB card.
3. **NF4 vs. INT8 is speed vs. quality.** INT8 was 3.90x to 3.94x slower than NF4 (188.667 to 191.551 s vs. 48.426 to 48.590 s) and used more memory. We attribute the slowdown to `bitsandbytes` `MatMul8bitLt` casting bf16 to fp16. In return INT8 removed NF4's grain and fixed the headline text.
4. **Distilled models do not want CFG.** On Z-Image-Turbo, any `guidance_scale` above 0 forces two forward passes per step (3.61 s to 7.85 to 7.88 s) and degrades the image. Keep it at 0.0.
5. **Batching does not buy throughput here.** At 1024x1024, going from batch 1 to batch 4 left throughput flat (about 56.3 img/min for FLUX.2-klein-4B, about 17.4 img/min for Z-Image-Turbo) while reserved memory grew.
6. **Image DiTs are not LLM decode.** A DiT runs a fixed number of parallel denoising steps over spatial latents, with no KV cache to grow, so latency scales linearly with steps and close to linearly with pixels, and keeping weights resident matters most. This is the opposite profile from the memory-bandwidth-bound, sequential MoE decode we measured in [Qwen4-35B-A3B-Colab-A100](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100).

### Colab gotchas

- **bitsandbytes installed mid-session:** diffusers caches the import check, so we patched `diffusers.utils.import_utils._bitsandbytes_available = True` and `diffusers.quantizers.bitsandbytes.utils.bnb = bnb` before quantized loads.
- **VRAM pinned by tracebacks:** IPython tracebacks kept tensors alive (9.85 GiB after Exp 2, 19.10 GiB after Exp 3). **Runtime, Restart session** returns VRAM to 0.00 GiB and keeps `/content/hf_cache` on disk. Disconnecting the runtime would also wipe the cache.

## Environment and pinned model revisions

- **Hardware:** NVIDIA A100-SXM4-40GB, compute capability 8.0, 39.49 GiB, no native FP8 tensor cores. Colab host with 83.47 GiB RAM.
- **Software:** Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, diffusers 0.43.0, transformers 5.24.1, accelerate 1.16.0, bitsandbytes 0.51.0, safetensors 0.8.0, huggingface_hub 1.33.0, `HF_HUB_ENABLE_HF_TRANSFER=1`.

| Model | Hugging Face repo | Pinned revision | Used in |
| :--- | :--- | :--- | :--- |
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` | `f332072aa78be7aecdf3ee76d5c247082da564a6` | Exp 1, 4 |
| FLUX.2-klein-4B | `black-forest-labs/FLUX.2-klein-4B` | `e7b7dc27f91deacad38e78976d1f2b499d76a294` | Exp 1, 2, 5 |
| Qwen-Image-2512 | `Qwen/Qwen-Image-2512` | `25468b98e3276ca6700de15c6628e51b7de54a26` | Exp 1, 2, 3 |

## Models excluded on 40 GiB

- **FLUX.2-dev** (`black-forest-labs/FLUX.2-dev`): gated behind an `HF_TOKEN` and about 105 GiB of weights.
- **HunyuanImage-2.1** (`tencent/HunyuanImage-2.1`): about 161 GiB, needs a custom `flash-attn==2.7.3` build, and generates at 2K only.

## Reproducibility

```text
image-gen-lab-a100/
├── README.md
├── .gitignore
├── notebooks/
│   └── 01-02-03-04-05-notebook-a100.ipynb   executed, outputs kept (29 MB)
├── docs/
│   └── REPORT.md                            the benchmark report
├── assets/                                  10 curated charts and grids
└── results/
    ├── exp1_baseline/                       suite records, per-model results, components, env
    ├── exp2_qwen_nf4_flux2_sweep/           qwen_opt_results, flux2_scaling, env
    ├── exp3_qwen_int8/                      qwen_int8_results
    ├── exp4_zimage_sweep/                   zimage_sweep
    └── exp5_flux2_editing/                  flux2_editing_results
```

- The notebook runs top to bottom in Colab on an A100 40GB runtime. Each experiment writes a timestamped run folder with CSV, JSON, a `SHA256SUMS` manifest and the generated PNGs.
- Each `SHA256SUMS` file covers that run's full artifact folder, including the full-resolution PNGs and logs that are not in this repo. Every CSV and JSON file here matches its checksum.
- `.gitignore` blocks model weights (`*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.gguf`, `*.onnx`, `hf_cache/`) and raw image archives. Only curated grids and charts are committed.
- The GitHub notebook preview can be slow because of the embedded image outputs.

## Notes on the numbers

Every number in this README and the report was checked against the CSV and JSON files in `results/` or the notebook's logged output. Two points to read with care:

- **Session holdover in Exp 2 and Exp 3.** The FLUX.2-klein-4B sweep and the INT8 run both started with about 9.85 / 9.99 GiB still held from the NF4 run. Their recorded peak VRAM includes it. For example, the sweep's 1024x1024 batch 1 peak (27.166 GiB allocated) minus the holdover matches the clean Exp 1 figure (17.324 GiB), and the batch 4 peak works out to about 22.97 GiB allocated on its own. Latencies are not affected.
- **Z-Image-Turbo baseline.** The suite summary gives 3.59 s mean and 3.60 s median. The best single image was 3.5787 s and the slowest was 3.6108 s.

## Russell's AI learning journey

This lab is one step in a wider path. Russell's other learning repos:

- [Russell-Study-ML](https://github.com/xqzr2000/Russell-Study-ML): study notes on machine learning.
- [Mario_Ops](https://github.com/xqzr2000/Mario_Ops): one Mario game played by several AI approaches, including a DDQN reinforcement learning agent.
- [Stanford-CS336-Llama-Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation): training GPT-2-class language models from scratch, a 23M Transformer and a 124M Llama.
- [Qwen4-35B-A3B-Colab-A100](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100): inference experiments on a Mixture-of-Experts LLM on a Colab A100.
- [Russells_SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR): an OCR vision-language model built on SmolLM2-1.7B and trained on Modal H100s.
- [cmu-11-768-assignment-1](https://github.com/xqzr2000/cmu-11-768-assignment-1): a ReAct agent harness with a local sandbox runtime.
- [cmu-11-768-assignment-2](https://github.com/xqzr2000/cmu-11-768-assignment-2): the second CMU 11-768 assignment, run in a Codespaces sandbox.
- [cmu-11-768-assignment-3](https://github.com/xqzr2000/cmu-11-768-assignment-3): reinforcement learning to fine-tune Qwen3.5-4B on Modal H100s.
- [Russells_BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent): a ReAct agent core in Python, built to be subclassed into specialized agents.
- **image-gen-lab-a100** (this repo): the first image generation project, benchmarking open-weight DiT pipelines.

The full prompt-to-image story of all five runs — which model we tested, every prompt, and what came out — is in [showcase/](../showcase/).
