# Awesome Streaming Digital Humans & Interactive World Models

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A curated list of classic and cutting-edge papers, open-source repositories, and resources on **Real-Time Streaming Video Generation**, **Full-Duplex Interactive Digital Humans (Avatars)**, and **Interactive / Code World Models**.

> **Core Evolution Track**:
> `Few-Step Distillation (DMD)` → `Autoregressive Streaming & Long-Horizon Extrapolation (Diffusion Forcing → CausVid → Self Forcing → SGF)` → `End-to-End Full-Duplex Audio-Visual World Models (Wan-Streamer, Duo)` → `Logic-Rendering Decoupled World Models (Code World Model)`

---

## Table of Contents

- [1. Few-Step Distillation & Autoregressive Streaming Foundations](#1-few-step-distillation--autoregressive-streaming-foundations)
- [2. Full-Duplex Interactive Digital Humans & Audio-Visual World Models](#2-full-duplex-interactive-digital-humans--audio-visual-world-models)
- [3. Code & Neuro-Symbolic World Models](#3-code--neuro-symbolic-world-models)
- [4. Quick Comparison](#4-quick-comparison)
- [5. Contributing](#5-contributing)

---

## 1. Few-Step Distillation & Autoregressive Streaming Foundations

Methods that make real-time, low-latency, and drift-free long-horizon video generation possible.

| Paper | Venue / Date | Links | Key Highlights |
| :--- | :--- | :--- | :--- |
| **DMD**: *One-step Diffusion with Distribution Matching Distillation* | CVPR 2024 | [arXiv](https://arxiv.org/abs/2311.18828) | Distills multi-step diffusion models into 1-step generators by minimizing KL divergence between real and fake score distributions. |
| **DMD2**: *Improved Distribution Matching Distillation for Fast Image Synthesis* | NeurIPS 2024 | [arXiv](https://arxiv.org/abs/2405.14867) · [GitHub](https://github.com/tianweiy/DMD2) | Removes regression loss, adds GAN loss & two time-scale update rule; the de-facto distillation backbone for real-time video models. |
| **Diffusion Forcing**: *Next-token Prediction Meets Full-Sequence Diffusion* | NeurIPS 2024 | [arXiv](https://arxiv.org/abs/2407.01392) · [GitHub](https://github.com/buoyancy99/diffusion-forcing) · [Page](https://boyuan.space/diffusion-forcing/) | Assigns independent noise levels per frame, unifying autoregressive next-token prediction with full-sequence diffusion. |
| **CausVid**: *From Slow Bidirectional to Fast Causal Video Generators* | CVPR 2025 | [arXiv](https://arxiv.org/abs/2412.07772) · [GitHub](https://github.com/tianweiy/CausVid) | Asymmetric distillation from bidirectional DiTs to fast causal autoregressive streaming generators with KV caching. |
| **Self Forcing**: *Bridging the Train-Test Gap in Autoregressive Video Diffusion* | NeurIPS 2025 (Spotlight) | [arXiv](https://arxiv.org/abs/2506.08009) · [GitHub](https://github.com/guandeh17/Self-Forcing) | Solves exposure bias via training-time autoregressive KV-cache rollout, holistic video-level loss, and rolling KV cache for real-time streaming. |
| **Self-Forcing++**: *Towards Minute-Scale High-Quality Video Generation* | 2025.10 | [arXiv](https://arxiv.org/abs/2510.02283) | Extends Self Forcing to minute-scale horizons (>20× training window) without quality collapse. |
| **Causal Forcing**: *Autoregressive Diffusion Distillation Done Right for High-Quality Real-Time Interactive Video Generation* | 2026.02 | [arXiv](https://arxiv.org/abs/2602.02214) · [GitHub](https://github.com/thu-ml/Causal-Forcing) | Resolves train-test distribution mismatch during ODE initialization on top of causal distillation. |
| **Self Gradient Forcing (SGF)**: *Native Long Video Extrapolation* | 2026.07 | [arXiv](https://arxiv.org/abs/2607.20368) · [GitHub](https://github.com/zhuang2002/Self_Gradient_Forcing) | Identifies the *historical context-gradient gap*; uses bounded two-pass training so future losses supervise how history is written into causal KV memory (5s training → minute-scale extrapolation). |
| **SGF+**: *Decoupling Gradient Flows for Autoregressive Video Generation* | 2026 | [GitHub](https://github.com/Zihan-Su/Self_Gradient_Forcing_Plus) | Decouples context-writing and denoising parameters to eliminate gradient conflicts for ultra-long rollouts. |

---

## 2. Full-Duplex Interactive Digital Humans & Audio-Visual World Models

End-to-end multimodal foundation models moving beyond cascaded `VAD → ASR → LLM → TTS → Avatar` pipelines.

| Paper | Organization / Date | Links | Key Highlights |
| :--- | :--- | :--- | :--- |
| **Wan-Streamer v0.1**: *End-to-end Real-time Interactive Foundation Models* | Alibaba Wan Team (2026.06) | [arXiv](https://arxiv.org/abs/2606.25041) · [Community Impl](https://github.com/windward47/Wan-Streamer-Replication) | Unified single-Transformer modeling interleaved text, audio, and video tokens via block-causal attention (~200ms model latency at 25 FPS). |
| **Wan-Streamer v0.2**: *Higher Resolution, Same Latency* | Alibaba Wan Team (2026.07) | [arXiv](https://arxiv.org/abs/2607.04443) | Introduces **Thinker–Performer** architecture (single-GPU Thinker + multi-GPU context-parallel Performer), scaling resolution to 640×368 @ 25 FPS at the same ~200ms latency. |
| **Wan-Streamer v0.3**: *Video = World + Event Stream* | Alibaba Wan Team (2026.07) | [arXiv](https://arxiv.org/abs/2607.15038) | Reframes pretraining as persistent *World* + time-varying *Event Stream* for open-vocabulary, full-duplex vision-language-action interaction. |
| **Duo v1**: *Duo: A Reciprocal World Model for Full-Duplex Interaction* | inclusionAI (2026.11) | [arXiv](https://arxiv.org/abs/2611.15131) · [GitHub](https://github.com/inclusionAI/Duo) | Couples **Intent** (autoregressive reasoning & turn-taking/interruption) and **Realization** (chunk-wise audiovisual generation) on a unified timeline with *Dual Rollout Distillation*; open weights + vLLM-Omni/SGLang-Omni support. |
| **TaoMate**: *Anchor-Guided Memory Bridging Evolving and Reference States for Real-Time Audio-Video Digital Human Generation* | Alibaba Taobao & Tmall Group (2026.07) | [arXiv](https://arxiv.org/abs/2607.24359) | Introduces an *anchor-guided persistent-memory framework* that preserves an immutable visual anchor while compressing completed audio-video blocks into fixed-capacity dynamic states for real-time long-form digital humans. |
| **TaoMate-HD**: *Progressive-Resolution Autoregressive Audio-Video Generation* | Alibaba Taobao & Tmall Group (2026.11) | [arXiv](https://arxiv.org/abs/2611.03394) | Coarse-to-fine progressive resolution (480p → 768p) streaming AV generation; solves **unfinished/truncated speech ("话说不完")** and repetition via *stage-local history*, *asymmetric text continuation training*, and *speech-completion training*. |

---

## 3. Code & Neuro-Symbolic World Models

Decoupling persistent world logic from neural visual rendering to achieve drift-free, controllable long-horizon worlds.

| Paper | Organization / Date | Links | Key Highlights |
| :--- | :--- | :--- | :--- |
| **Code World Model 1.0**: *Coding Agent as World Brain* | Westlake Univ. & NTU (2026.08) | [arXiv](https://arxiv.org/abs/2608.25927) · [GitHub](https://github.com/buaacyw/code-world-model) | Uses a coding agent to maintain persistent world state and executable rules, paired with a video diffusion renderer for consistent visual realization. |
| **Code World Model 2.0**: *Towards Infinite Controllable Video Generation* | Westlake Univ. & NTU (2026.11) | [arXiv](https://arxiv.org/abs/2611.22925) | Introduces *Invoker-Render* and *ProForcing* driven by structural proxies for infinite-horizon, drift-free controllable streaming video. |

---

## 4. Quick Comparison

| Category | Representative Work | Core Problem Solved | Key Mechanism |
| :--- | :--- | :--- | :--- |
| **Distillation** | DMD / DMD2 | Multi-step diffusion too slow for real-time | Distribution matching via real/fake score KL |
| **Streaming AR** | Self Forcing | Exposure bias in autoregressive video | Training-time KV-cache self-rollout |
| **Extrapolation** | Self Gradient Forcing | Frozen KV cache blocks memory supervision | Bounded two-pass context-gradient reconstruction |
| **Full-Duplex** | Wan-Streamer | High latency in cascaded avatar pipelines | Unified Transformer + Thinker–Performer |
| **Reciprocal WM** | Duo v1 | World models lack native cognition/turn-taking | Intent + Realization + Dual Rollout Distillation |
| **Streaming Avatar** | TaoMate / TaoMate-HD | Unfinished/truncated speech & long-horizon drift | Anchor-guided memory + speech-completion & continuation training |
| **Code WM** | Code World Model | Long-horizon logic/state drift in pixel WMs | Coding Agent brain + neural video renderer |

---

## 5. Contributing

Pull requests and issues are warmly welcome! If you'd like to add a paper or repository:
1. Fork this repository.
2. Add the entry to the appropriate section with its **Title**, **Venue/Date**, **arXiv / GitHub links**, and a concise **1-sentence highlight**.
3. Open a Pull Request.
