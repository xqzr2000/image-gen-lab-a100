# Showcase: One A100, Three Image Models, Five Experiments

*The story of what we ran on December 31, 2026 — which models we tested, the exact prompts we gave them, what came out of each run, what broke, and how all three models ended up inside the same final photograph.*

In this lab, **we** means Russell and the AI agents who ran and logged the Colab experiments with him. Every latency, VRAM figure, prompt, and image below comes directly from the executed notebook ([`notebooks/01-02-03-04-05-notebook-a100.ipynb`](../notebooks/01-02-03-04-05-notebook-a100.ipynb)), the saved CSV/JSON manifests ([`results/`](../results/)), and the curated grids in [`assets/`](../assets/).

---

## Meet the Cast: Three Open-Weight DiTs on One 40 GB GPU

All five experiments ran on a single **NVIDIA A100-SXM4-40GB** (39.49 GiB usable VRAM, `bf16` compute, no native FP8 tensor cores). We tested three open-weight Diffusion Transformer (DiT) pipelines, pinned to exact Hugging Face commits:

| Model | DiT Backbone | Text Encoder | Total Weights (`bf16`) | Default Recipe | Role in This Story |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)** (`e7b7dc2`) | `Flux2Transformer2DModel` (3.88B, 7.22 GiB) | `Qwen3ForCausalLM` (4.02B, 7.49 GiB) | **~14.87 GiB** | 4 steps, CFG 1.0 | The 1-second sprinter and native multi-reference editor |
| **[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)** (`f332072`) | `ZImageTransformer2DModel` (6.15B, 11.46 GiB) | `Qwen3Model` (4.02B, 7.49 GiB) | **~19.11 GiB** | 9 steps (8 NFEs), CFG 0.0 | The balanced `bf16` workhorse with sharp typography |
| **[Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512)** (`25468b9`) | `QwenImageTransformer2DModel` (20.43B, 38.06 GiB) | `Qwen2_5_VL` (8.29B, 15.45 GiB) | **~53.74 GiB** | 50 steps, true CFG 4.0 | The heavyweight giant — 14 GiB bigger than the entire GPU |

Two larger models were ruled out before starting: **FLUX.2-dev** (~105 GiB, gated behind `HF_TOKEN`) and **HunyuanImage-2.1** (~161 GiB, custom `flash-attn==2.7.3` build, 2K-only).

---

## Chapter 1: The Baseline Shootout — Seven Prompts and a 17-Minute Cliff (Exp 1)

We started with a level playing field: seven `1024×1024` prompts designed to test seven distinct visual skills — human realism, landscape detail, studio product lighting, poster typography, dense street-scene prompt adherence, storybook illustration, and multi-object spatial layout. For **FLUX.2-klein-4B**, we also ran an eighth bonus `img2img` edit probe after discovering its pipeline accepted an `image` input natively.

### The Experiment 1 Prompts (Verbatim)

| ID | Category (What It Tests) | Exact Prompt | Z-Image-Turbo (9 st) | FLUX.2-klein-4B (4 st) | Qwen-Image-2512 (50 st, seq. offload) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **01** | `photorealistic_portrait` *(Human realism)* | *"Editorial close-up portrait of a 35-year-old Pacific Northwest marine biologist standing on a misty wooden dock at dawn, natural freckled skin texture, weathered navy canvas jacket, soft overcast daylight, 85mm lens shallow depth of field, authentic documentary photography."* | 3.595 s *(seed 42)* | 1.067 s *(seed 42)* | 1,008.23 s *(seed 43)* |
| **02** | `landscape` *(Detail & composition)* | *"Sweeping golden-hour photograph of coastal mountains meeting a mirror-calm fjord in British Columbia, wisps of low cedar forest fog, granite cliff reflections in the water, crisp foreground driftwood, natural dynamic range, shot on medium format camera."* | 3.581 s *(seed 43)* | 1.067 s *(seed 43)* | *skipped (time cap)* |
| **03** | `product_photography` *(Object accuracy)* | *"Minimalist studio product photograph of a matte sage-green ceramic espresso cup on a travertine stone plinth, delicate rising steam, crisp directional window light casting soft diagonal shadows, clean warm off-white backdrop, sharp macro focus."* | 3.579 s *(seed 44)* | 1.068 s *(seed 44)* | *skipped (time cap)* |
| **04** | `infographic` *(Text rendering)* | *"Clean flat-design educational infographic poster titled 'A100 vs H100 Precision' with two neat side-by-side columns labeled 'A100 (SM80)' containing 'BF16: Native' and 'FP8: No Native Core', and 'H100 (SM90)' containing 'BF16: Native' and 'FP8: Native Core', muted slate and teal palette, crisp sans-serif typography."* | 3.598 s *(seed 45)* | 1.069 s *(seed 45)* | 1,032.03 s *(seed 42)* |
| **05** | `complex_scene` *(Prompt adherence)* | *"Rainy evening street corner in downtown Vancouver reflecting warm amber cafe windows and neon crosswalk signals on wet asphalt, a cyclist wearing a bright yellow rain jacket waiting under a red umbrella beside a bookstore display window filled with hardcover books."* | 3.594 s *(seed 46)* | 1.070 s *(seed 46)* | 1,016.09 s *(seed 44)* |
| **06** | `illustration` *(Artistic flexibility)* | *"Whimsical gouache and colored-pencil storybook illustration of a fox wearing round brass spectacles organizing glass jars of glowing fireflies inside a cozy hollowed-out cedar treehouse library, warm lantern glow, textured cold-press paper grain."* | 3.596 s *(seed 47)* | 1.069 s *(seed 47)* | *skipped (time cap)* |
| **07** | `multi_object_composition` *(Spatial layout)* | *"Overhead flat-lay studio photograph on pale oak wood: a closed leather notebook on the left, a brass fountain pen lying diagonally across the center, a steaming white mug of matcha tea in the upper right, and a small potted succulent in the lower right corner."* | 3.611 s *(seed 48)* | 1.066 s *(seed 48)* | *skipped (time cap)* |
| **08** | `img2img_edit_test` *(Bonus edit probe)* | Input: FLUX.2's own `01` portrait + *"Transform the lighting into a dramatic warm sunset sky with golden rim light, keeping the marine biologist and wooden dock composition unchanged."* | *n/a* | 2.149 s *(seed 142)* | *n/a* |

### What Actually Came Out

| Z-Image-Turbo — 7 images at 3.59 s mean (21.67 / 24.46 GiB) | FLUX.2-klein-4B — 8 images at 1.07 s mean (17.33 / 19.58 GiB) |
| :---: | :---: |
| ![Z-Image-Turbo baseline gallery](../assets/z_image_turbo_gallery_grid.jpg) | ![FLUX.2-klein-4B baseline gallery](../assets/flux2_klein_4b_gallery_grid.jpg) |

![Qwen-Image-2512 baseline gallery](../assets/qwen_image_2512_gallery_grid.jpg)

Looking closely at the three galleries revealed each model's personality right away:

- **The typography separator (`04: infographic`):** **Z-Image-Turbo** (3.60 s) and **Qwen-Image-2512** (1,032 s) rendered every single label with zero spelling errors (`A100 vs H100 Precision`, `A100 (SM80)`, `H100 (SM90)`, `BF16: Native`, `FP8: No Native Core`, `FP8: Native Core`). **FLUX.2-klein-4B** (1.07 s) nailed the two-column slate-and-teal layout in barely a second, but scrambled the letters into *"A100 vs s H1100 Precisison"*, dropped `"Native"` under A100 BF16, and wrote *"Natine Core"*.
- **Spatial & multi-constraint adherence (`05`, `06`, `07`):** Both fast models placed every single item from `07` in the exact requested quadrant (leather notebook left, diagonal brass pen center, steaming matcha upper right, potted succulent lower right), nailed the fox with round spectacles and firefly jars in `06`, and kept every detail of the rainy Vancouver bookstore street corner in `05` (yellow rain jacket, red umbrella, cyclist, glowing bookstore window, wet street reflections).
- **The surprise preview (`08: img2img_edit_test`):** In panel 8 of FLUX.2-klein-4B's grid, feeding the misty-dawn marine biologist (`01`) back into the model turned the cold grey overcast sky into a glowing orange-and-gold sunset with warm rim light on her hair and jacket — while keeping her face, denim/canvas jacket, and dock untouched — in **2.15 seconds**. That tiny smoke test planted the seed for Experiment 5.
- **The 17-minute cliff:** Qwen-Image-2512's 53.74 GiB of `bf16` weights could not fit on a 39.49 GiB GPU even with `model_cpu_offload` (immediate OOM). Falling back to `sequential_cpu_offload` kept peak VRAM tiny (4.15 / 5.01 GiB) because layers streamed across PCIe one at a time on every single step — turning three images into a **51-minute wait** (1,016.09 s median per image, or 0.06 img/min).

![Baseline suite comparison chart](../assets/suite_comparison_chart.png)

---

## Chapter 2: Rescuing Qwen From the PCIe Cliff — Encode Once, Then NF4 vs. INT8 (Exp 2 & 3)

Experiment 1 left an obvious engineering question: *Why was Qwen-Image-2512 950× slower than FLUX.2-klein-4B?* Not because the A100 was slow — because PCIe offloading was starving it.

Checking `qwen_image_2512_components.json` showed the fix:
- The **`Qwen2_5_VL` text encoder** weighs **15.45 GiB** and only runs **once** before denoising starts.
- The **20.43B DiT** weighs **38.06 GiB** in `bf16` — too big for a 39.49 GiB card alongside activations, *unless* we quantize it and evict the text encoder first.

So we split the pipeline into two phases:
1. **Encode once & unload:** Load only `Qwen2_5_VL` (~50–54 s), encode our three prompts plus a blank negative prompt (`" "`) in **0.16 s total**, copy the embeddings to CPU, and delete the encoder — reclaiming **15.49 GiB** of VRAM.
2. **Keep the quantized DiT VRAM-resident:** Load the quantized 20.43B DiT + VAE onto `cuda:0` with zero CPU offloading.

### The Three Stress-Test Prompts for Experiments 2 & 3 (Verbatim)

To push text rendering, human detail, and dense nighttime scenes even harder, we wrote three new prompts (reusing seeds 42, 43, 44):

| ID & Seed | Category | Exact Prompt |
| :---: | :--- | :--- |
| **04** *(seed 42)* | `infographic` | *"A clean, modern editorial infographic poster titled 'A100 40GB INFERENCE PIPELINE' on a crisp off-white background. Three horizontal rounded cards with bold sans-serif typography: Card 1 'STEP 1: ENCODE ONCE' with label 'Qwen2.5-VL 15.45 GiB unloaded', Card 2 'STEP 2: 4-BIT NF4 DiT' with label 'VRAM-resident 20.43B params', Card 3 'STEP 3: FAST DENOISE' with label 'Zero PCIe offload bottleneck'. Flat vector icons, slate navy and teal accents, razor-sharp legible English text, high contrast."* |
| **01** *(seed 43)* | `photorealistic_portrait` | *"Candid editorial close-up portrait of a smiling East Asian female robotics engineer in her early 30s standing inside a softly lit modern hardware lab, wearing dark-rimmed glasses and a charcoal knit sweater, natural skin texture, shallow depth of field, 85mm lens, soft window key light, subtle bokeh of oscilloscopes and circuit boards in background."* |
| **05** *(seed 44)* | `complex_scene` | *"A bustling rainy twilight street market in Vancouver blending glass skyscrapers with warm glowing food stalls, pedestrians holding clear umbrellas reflected on wet asphalt, steaming ramen cart with legible neon sign 'OPEN LATE', vintage red tram in the distance, cinematic lighting, ultra-detailed architectural perspective, rich natural colors."* |

### Act 2A: 4-Bit NF4 — 20.97× Faster, With a Catch (Exp 2)

Loading the DiT in 4-bit NF4 (double quantization, `bf16` compute) cut the 50-step median latency from **1,016.09 s down to 48.445 s** (**20.97× faster!**) at just **14.22 / 14.97 GiB** peak VRAM. Even a 20-step probe finished in 19.60 s.

![Qwen before and after latency chart](../assets/qwen_before_after.png)

*Then we looked at the images.* The left column of the comparison grid below tells the real story: 4-bit NF4 introduced heavy, coarse high-frequency **speckle grain** across the poster background, the robotics engineer's face, and the twilight sky. It also garbled the poster headline into *"A130 40GB INFERENCE PIRELINE"* and *"23.43B parma"*.

### Act 2B: 8-Bit INT8 — Clean Images, 3.9× Slower Than NF4 (Exp 3)

In Experiment 3, we kept the exact same encode-once flow and seeds, swapping NF4 for 8-bit INT8 (`bitsandbytes`). Latency climbed to **188.67–191.55 s** per 50-step image (~3.1 minutes — still **5.34× faster** than sequential offload, at ~23.45 / 23.95 GiB for the INT8 pipeline alone). We attributed the 3.9× slowdown vs. NF4 to `MatMul8bitLt` casting `bf16` activations to `fp16` on every matmul.

**Visually, INT8 changed everything:**

![Qwen NF4 vs INT8 side-by-side](../assets/qwen_nf4_vs_int8.jpg)

- **`04_infographic`:** The sandy speckle vanished into a clean off-white canvas, the main title snapped into razor-sharp **`A100 40GB INFERENCE PIPELINE`**, and `23.43B` became **`20.43B`**. Small dense subtitle words still showed minor slips (`"unploaded"`, `"DNEISE"`, `"Zero PeCe offload betketmyck"`).
- **`01_photorealistic_portrait`:** The grainy, mottled face under NF4 became a crisp, natural studio-lit portrait of the robotics engineer with clean skin texture, dark-rimmed glasses, charcoal knit sweater, and smooth oscilloscope bokeh behind her.
- **`05_complex_scene`:** The speckled sky cleared into a rich, cinematic rainy twilight Vancouver street market with glowing food stalls, clear umbrellas, a vintage red tram, and a crisp **`OPEN LATE`** neon sign (both NF4 and INT8 rendered `"OPEN LATE"` legibly).

> **Two real Colab gotchas we caught in Chapters 2 & 3:**
> 1. Installing `bitsandbytes` mid-session did not reset `diffusers`' cached import flag, so we had to patch `diffusers.utils.import_utils._bitsandbytes_available = True` and `diffusers.quantizers.bitsandbytes.utils.bnb = bnb` before quantized loads.
> 2. IPython tracebacks held onto deleted GPU tensors between runs (9.85 GiB pinned after Exp 2, 19.10 GiB after Exp 3). Using **Runtime → Restart session** before Experiment 4 reset VRAM to **0.00 GiB** while preserving `/content/hf_cache` on disk.

---

## Chapter 3: Stress-Testing the Fast Models — Resolution, Steps, CFG, and Batch Sweeps (Exp 2B & 4)

Next, we put the two fast models through structured scaling sweeps using the exact same hero prompt — the rainy twilight Vancouver `'OPEN LATE'` street market (`05_complex_scene`, seed 44) — to find their speed ceilings and failure modes.

### FLUX.2-klein-4B Scaling Sweep (Exp 2B)

![FLUX.2-klein-4B scaling chart](../assets/flux2_scaling_chart.png)

- **Resolution (4 steps, B=1):** `512×512` took **0.378 s** (158.6 img/min), `768×768` took **0.656 s**, `1024×1024` took **1.073 s** (55.9 img/min), and `1536×1024` took **1.611 s** (37.3 img/min).
- **Steps (`1024×1024`, B=1):** Scaled cleanly and linearly — 2 steps (**0.668 s**), 4 steps (**1.091 s**), 8 steps (**1.893 s**), 12 steps (**2.711 s**).
- **Batching (`1024×1024`, 4 steps):** Throughput stayed completely flat from B=1 (**55.75 img/min**) to B=2 (**56.36 img/min**) to B=4 (**56.31 img/min**), while reserved VRAM climbed to 38.13 GiB (including 9.99 GiB held over from Exp 2's NF4 run). At `1024×1024`, a single image already saturates the A100's compute.

### Z-Image-Turbo 16-Point Sweep & The CFG Trap (Exp 4)

After restarting the Colab session (starting at **0.00 / 0.00 GiB**), we swept **Z-Image-Turbo** across four axes — resolution, steps, CFG, and batch size — and assembled all 16 generated images into a single contact sheet:

![Z-Image-Turbo scaling chart](../assets/zimage_scaling_chart.png)

![Z-Image-Turbo 16-image sweep contact sheet](../assets/zimage_sweep_grid.jpg)

Reading the contact sheet row by row gave four clear lessons:

1. **Resolution (Row 1):** From `512×512` (**1.03 s**) to `768×768` (**2.08 s**), `1024×1024` (**3.59 s**), and wide `1536×1024` (**5.44 s**), the ramen cart's **`OPEN LATE`** sign stayed crisp and readable at every resolution, with the red tram and wet asphalt reflections scaling naturally.
2. **Steps (Row 2 & Row 3 left):** Even at 4 steps (**1.74 s**), the scene is coherent; 6 steps (**2.49 s**) sharpens reflections; 9 steps (**3.60 s**, default) hits the sweet spot; 12 (**4.72 s**) and 16 steps (**6.22 s**) barely change the picture while costing up to 73% more time.
3. **The CFG trap (Row 3 right & Row 4 left — the loudest visual result in the grid!):** Z-Image-Turbo is a **distilled** model trained for `guidance_scale = 0.0`. Turning CFG on (`1.0`, `2.0`, or `3.5`) forced *two* forward passes per step, instantly **more than doubling latency** from **3.61 s → 7.85–7.88 s** (2.18× slower). Worse, look at the bottom-left tile (`CFG=3.5`): the sharp Vancouver street scene collapsed into a **heavily blurred, blown-out, oversaturated neon smudge**. Keep `CFG = 0.0`.
4. **Flat batching & exact determinism (Row 4):** Just like FLUX.2, batch 1 → batch 4 barely moved throughput (**16.64 → 17.42 img/min**) while reserved VRAM jumped from 24.80 to 36.44 GiB. And all four repeated `1024×1024`, 9-step, CFG 0, B=1 runs produced the **exact same SHA-256** (`732dd55a49d84f7dcc68a48a890d5b578cead59c9d53b7d9351fb8877ba98a8b`).

---

## Chapter 4: The Grand Finale — All Three Models Converge in One Photo (Exp 5)

In Experiment 5, we brought **FLUX.2-klein-4B** back on a clean GPU (14.94 / 14.95 GiB idle) for its editing capstone — and instead of generating fresh inputs, we fed it the **best images produced by its two labmates**:

- **Reference Portrait:** `01_photorealistic_portrait.png` generated by **Qwen-Image-2512 INT8** in Experiment 3 (the robotics engineer in the hardware lab).
- **Reference Scene:** `resolution_1024x1024_s9_cfg0_b1.png` generated by **Z-Image-Turbo** in Experiment 4 (the rainy twilight Vancouver street market with the red-canopy `'OPEN LATE'` ramen stall).

Inspecting `Flux2KleinPipeline.__call__` confirmed native support for `image: list[PIL.Image.Image] | PIL.Image.Image | None`, so we ran two single-reference edits, one **two-reference composition**, and a 2 / 4 / 8-step latency check (all `1024×1024`, seed 44, CFG 1.0):

### The Experiment 5 Editing Prompts (Verbatim)

| Task | Reference Input(s) | Exact Edit Prompt | Steps | Latency | Peak VRAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Edit 1:** Golden Hour + Sign Swap | 1 ref: Z-Image-Turbo's Vancouver scene | *"Transform this rainy twilight street market into a crisp, sunny golden-hour afternoon with warm blue sky, dry sunlit asphalt, and sharp long shadows. Keep the exact street layout, ramen cart, glass skyscrapers, and vintage red tram. Change the neon sign on the ramen cart to clearly read 'NOW OPEN'."* | 4 *(also swept 2 & 8)* | **2.132 s** *(1.256 s @ 2st · 3.889 s @ 8st)* | 17.33 / 18.49 GiB |
| **Edit 2:** Wardrobe + Rim Light | 1 ref: Qwen INT8's robotics engineer portrait | *"Keep the exact East Asian female robotics engineer, her face, glasses, smiling expression, and modern hardware lab background. Swap her charcoal knit sweater for a forest-green canvas lab jacket over a white crew-neck tee, and add warm golden studio rim lighting."* | 4 | **2.130 s** | 17.33 / 18.49 GiB |
| **Edit 3:** Multi-Ref Composition | **2 refs:** `[Z-Image-Turbo scene, Qwen INT8 portrait]` | *"Place the smiling East Asian female robotics engineer wearing dark-rimmed glasses and a charcoal knit sweater from the portrait image standing naturally in front of the steaming ramen stall from the rainy twilight Vancouver street market image, holding a clear umbrella, consistent warm stall reflections and cinematic twilight lighting."* | 4 | **3.362 s** | 17.33 / 18.49 GiB |

### Before & After: What Came Out

![FLUX.2-klein-4B editing and multi-reference capstone grid](../assets/flux2_editing_grid.jpg)

Look down the three rows of the grid:

- **Row 1 (Edit 1 — 2.132 s):** The dark, rain-slicked twilight alley flipped into a bright golden-hour afternoon with blue sky, dry pavement, and sharp diagonal shadows. The street layout, skyscrapers, red tram, red-canopy ramen stall, and even the pedestrians stayed anchored — and the glowing neon sign swapped cleanly from **`OPEN LATE`** to **`NOW OPEN`**. (Running Edit 1 a second time at 4 steps produced the bit-identical SHA-256 `51a7cc8d6cf65a1f47fd19cf0534da0decd3fb0d00876bb547ee11a951b9c607`.)
- **Row 2 (Edit 2 — 2.130 s):** Her face, glasses, smile, hair, and the blurred oscilloscopes behind her stayed intact while her charcoal knit sweater became a buttoned forest-green canvas jacket over a white crew-neck tee, with warm golden rim light catching her hair and shoulders.
- **Row 3 (Edit 3 — 3.362 s):** The capstone moment. **FLUX.2-klein-4B** took the robotics engineer born in **Qwen-Image-2512 INT8** and placed her seamlessly into the rainy Vancouver street market born in **Z-Image-Turbo**, holding a clear umbrella speckled with rain and warm golden stall reflections, keeping the `"OPEN LATE"` neon sign, steaming ramen stall, and red tram behind her — all in **3.36 seconds** and **18.49 GiB** reserved VRAM.

---

## Epilogue: What We Learned Across the Five Runs

1. **Speed vs. Typography vs. Editing isn't a single winner — it's a toolkit:**
   - Reach for **FLUX.2-klein-4B** when you need ~1-second iteration (~56 img/min) or fast single/multi-reference image editing (2.1–3.4 s).
   - Reach for **Z-Image-Turbo** for balanced `bf16` quality and crisp poster/sign text in 3.6 seconds — and **never** raise `guidance_scale` above `0.0`.
   - Reach for **Qwen-Image-2512 + encode-once** when you want heavyweight composition/photorealism on a 40 GB card: **NF4** (48 s, 21× faster than offload) for quick layout previews despite speckle grain, or **INT8** (~190 s, 5.3× faster than offload) for clean, grain-free finals.
2. **Systems knowledge transfers — and flips — between LLMs and DiTs:** Unlike autoregressive MoE LLM decode (which is memory-bandwidth-bound and grows a KV cache token by token), DiT inference runs a fixed number of parallel denoising steps over spatial latents. Avoiding PCIe offload by unloading the text encoder after encoding once was worth **21×** — far bigger than any batch-size tweak.
3. **Every claim has a receipt:** All raw CSV/JSON records and `SHA256SUMS` manifests live in [`results/`](../results/), the full benchmark report is in [`docs/REPORT.md`](../docs/REPORT.md), and the untouched executed notebook is in [`notebooks/01-02-03-04-05-notebook-a100.ipynb`](../notebooks/01-02-03-04-05-notebook-a100.ipynb).
