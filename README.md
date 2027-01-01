# A100-40GB Open-Weight Image Generation Lab

My first hands-on project with modern image generation: three open-weight diffusion transformer models, five experiments, one NVIDIA A100 40GB in Google Colab.

"I" is Russell. "We" is me and the Colab agent, powered by Gemini: I chose the goals, the models and the GPU budget, and the agent ran and logged the experiments.

## How this started

Before this lab, a GAN was the only image generation model I had practised. It was a small one, trained on CIFAR-10. You give it one of ten class labels, and it gives you a 32x32 picture.

<img src="assets/gan_cifar10_samples.jpg" width="420" alt="Samples from my CIFAR-10 conditional GAN after 50 epochs, one row per class">

*My GAN after 50 epochs, one row per class. The full notebook is [notebooks/00-gan-cifar10-tutorial.ipynb](notebooks/00-gan-cifar10-tutorial.ipynb), polished with the Colab agent.*

Then I saw the news about Qwen-Image-3.5. I first thought it was Qwen3.5 with an image generation function added. It isn't. It is a different model from the Qwen3.5 I used in my [CMU 11-768 Assignment 3](https://github.com/xqzr2000/cmu-11-768-assignment-3) project.

Qwen-Image is a family of image models, and the open ones are built on a **diffusion transformer (DiT)**. That is different from the LLMs and VLMs I had learned so far.

So I started this lab. As usual, the best way to learn something is real hands-on work.

> **Which Qwen did we run?** Qwen-Image-3.5 launched on December 30, 2026 as an API, with no public weights and no published architecture, so it can't be run on our own GPU. This lab uses Qwen-Image-2512, an earlier open-weight model from the same family.

## How is a diffusion transformer different from an LLM?

Both use transformers. The difference is what they produce, and how.

```text
LLM:  prompt → predict the next token → add it → repeat → text

DiT:  prompt → text encoder ─┐
      random noise ──────────┴→ remove some noise → repeat → VAE decoder → image
```

| | LLM | Diffusion transformer |
| :--- | :--- | :--- |
| Output | Text, one token at a time | The whole image at once, refined step by step |
| Starts from | The prompt | Random noise, guided by the prompt |
| One pass gives | The next token | A slightly cleaner version of the whole image |
| Number of passes | Grows with the length of the answer | Set before it starts: 4, 9 or 50 steps in this lab |
| Attention | Each token looks back at earlier tokens | All parts of the image look at each other |
| Trained to | Predict the next token | Predict how to move from noise towards a real image |

- **Compared with a VLM:** a VLM can take an image in, but what it writes is still text. Here text goes in and an image comes out.
- **Compared with my GAN:** the GAN draws in one pass from a class label. These models take several passes, and they can follow a full sentence.
- **Where they meet:** all three models here have a Qwen language model inside. It reads the prompt, and the diffusion transformer draws the picture.

## The models we tried

| Model | Diffusion transformer | Text encoder (reads the prompt) | Steps | What it was best at |
| :--- | :---: | :---: | :---: | :--- |
| [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | 3.88B | Qwen3, 4.02B | 4 | Speed (about 1 s per image) and image editing |
| [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | 6.15B | Qwen3, 4.02B | 9 | Balance: 3.6 s per image, with readable text |
| [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) | 20.43B | Qwen2.5-VL, 8.29B | 50 | The largest of the three. Too big for the GPU until we quantized it |

## From prompt to image

We gave all three models the same prompt:

> *Rainy evening street corner in downtown Vancouver reflecting warm amber cafe windows and neon crosswalk signals on wet asphalt, a cyclist wearing a bright yellow rain jacket waiting under a red umbrella beside a bookstore display window filled with hardcover books.*

| FLUX.2-klein-4B | Z-Image-Turbo | Qwen-Image-2512 |
| :---: | :---: | :---: |
| ![FLUX.2-klein-4B result](assets/example_flux2_klein_4b.jpg) | ![Z-Image-Turbo result](assets/example_z_image_turbo.jpg) | ![Qwen-Image-2512 result](assets/example_qwen_image_2512.jpg) |
| 4 steps, 1.07 s | 9 steps, 3.59 s | 50 steps, 1,016 s* |

All three drew the yellow jacket, the red umbrella, the bookstore window and the wet street. What the prompt left open, such as the building and the camera angle, each model filled in its own way.

\* This first Qwen run was slow because the model didn't fit on the GPU, so its weights were streamed from CPU memory at every step. We fixed that in Experiments 2 and 3.

## What we found

1. **Keeping the model on the GPU matters most.** We ran Qwen's text encoder once, unloaded it, and quantized the rest to 4-bit (NF4). The median time fell from 1,016 s to 48 s per image, about 21x faster.
2. **4-bit is fast, 8-bit is clean.** NF4 left visible grain. INT8 took about 190 s but removed the grain and fixed the poster headline.
3. **More guidance is not always better.** Z-Image-Turbo is designed to run with guidance (CFG) at 0. Any higher setting we tried made it about 2.2x slower, and at 3.5 the image was blurred and oversaturated.
4. **These models can edit, too.** FLUX.2-klein-4B took a person from a Qwen image and a street from a Z-Image image, and combined them in 3.4 s:

![FLUX.2-klein-4B editing results](assets/flux2_editing_grid.jpg)

## Where to look next

- [showcase/](showcase/): the full story, with every prompt and what came out
- [docs/REPORT.md](docs/REPORT.md): the benchmark report
- [notebooks/01-02-03-04-05-notebook-a100.ipynb](notebooks/01-02-03-04-05-notebook-a100.ipynb): the five experiments, executed in Colab with all outputs
- [notebooks/00-gan-cifar10-tutorial.ipynb](notebooks/00-gan-cifar10-tutorial.ipynb): the GAN I started from, also with its outputs
- [results/](results/): the raw CSV and JSON records
- [docs/README-archive-2026-12-31.md](docs/README-archive-2026-12-31.md): the previous README, with full tables, pinned model versions and Colab notes

## My other learning projects

- [Russell-Study-ML](https://github.com/xqzr2000/Russell-Study-ML): study notes on machine learning
- [Mario_Ops](https://github.com/xqzr2000/Mario_Ops): one Mario game played by several AI approaches, including a DDQN reinforcement learning agent
- [Stanford-CS336-Llama-Adaptation](https://github.com/xqzr2000/Stanford-CS336-Llama-Adaptation): training language models from scratch
- [Qwen4-35B-A3B-Colab-A100](https://github.com/xqzr2000/Qwen4-35B-A3B-Colab-A100): running a Mixture-of-Experts LLM on a Colab A100
- [Russells_SmolOCR](https://github.com/xqzr2000/Russells_SmolOCR): an OCR vision-language model built on SmolLM2-1.7B
- [cmu-11-768-assignment-1](https://github.com/xqzr2000/cmu-11-768-assignment-1): a ReAct agent harness with a local sandbox runtime
- [cmu-11-768-assignment-2](https://github.com/xqzr2000/cmu-11-768-assignment-2): the second CMU 11-768 assignment, run in a Codespaces sandbox
- [cmu-11-768-assignment-3](https://github.com/xqzr2000/cmu-11-768-assignment-3): reinforcement learning to fine-tune Qwen3.5-4B on Modal H100s
- [Russells_BaseAgent](https://github.com/xqzr2000/Russells_BaseAgent): a ReAct agent core in Python
