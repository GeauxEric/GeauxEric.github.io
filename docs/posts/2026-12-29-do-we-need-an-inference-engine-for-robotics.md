---
title: Do we need an inference engine for robotics?
date: 2026-12-29
tags: [vla, wam, sglang, vllm-omni, serving]
status: draft
---

# Do we need an inference engine for robotics?

Recently, I came across the
[SGLang robotics project](https://github.com/sgl-project/sglang/issues/53203). Soon after, I noticed
[vLLM-Omni](https://github.com/vllm-project/vllm-omni) aiming at the same goal: a shared inference
engine for modern robot policies. Their target includes Vision-Language-Action (VLA) models, which map camera images and text directly to motor commands. It
also includes video-based World Action Models (WAMs).

From my work in robotics and autonomous driving, that surprised me. Robotics has always been
fragmented. Sensors, robot hardware, control loops, and deployment stacks vary widely across
projects. Large Language Models (LLMs) share one input-output schema—tokens in, tokens out—and one
autoregressive decode loop. A general inference engine makes obvious sense there. Robot policies
have never looked that uniform. I dug into recent VLA and WAM papers to catch up. I also read the
SGLang and vLLM-Omni roadmaps to see if a shared engine holds up.

Here is what I found:

- **Interfaces are converging.** Model internals still vary widely. Yet inputs, outputs, and configs
  are settling down. Most take cameras, text, and state, and emit an *action chunk* (a short
  sequence of future commands).
- **The case is weaker than for LLMs.** LLMs share one token schema and one decode loop, so one
  engine fits almost everywhere. Robot policies vary much more in inputs, internals, and real-time
  constraints.
- **A shared engine still pays off.** Different policies hit the same serving problems: dual-rate
  control, deadlines, batching, and episode state. Building those pieces once lets teams swap new
  models without rewriting robot code. It also handles multi-GPU policies, robot workcells, parallel
  simulators, and online Reinforcement Learning (RL).
- **Multi-robot efficiency has limits.** A shared engine shines when serving many robots
  concurrently. A single robot running on its own GPU only ever runs at batch size 1. Mobile or
  field robots also cannot rely on a remote server for fast control when the network drops.

The rest of the post has four parts. Section 1 compares eight representative VLA and WAM
architectures. Section 2 covers the serving problems shared across models. Section 3 examines when a
robotics inference engine pays off and when concurrent multi-robot serving breaks down. Section 4
looks at how SGLang and vLLM-Omni approach this today.

## Eight representative VLA and WAM architectures

To see whether a shared inference engine makes sense, we first need to compare the models it would
serve. Kawaharazuka et al.[^kawaharazuka2025] reviewed VLA architectures and design trade-offs. 
Here I focus on serving interfaces: each model's **inputs**, **outputs**, and **inference
configuration**.

I follow the seven sensorimotor VLA families from Kawaharazuka et al.[^kawaharazuka2025] (Figure 1)
and add an eighth: the 2026 World Action Model (WAM) family, represented by Cosmos Policy[^kim2026]
(Figure 2). A WAM adapts a pretrained video-diffusion model to generate robot actions alongside
future video frames. All model sizes, speeds, and hardware figures in Table 1 come from each paper's
reported numbers.

![Architecture of sensorimotor models for VLA](../notes/assets/vla-architectures.png)

*Figure 1. Seven representative sensorimotor VLA architectures (source: Figure 4 of Kawaharazuka et
al.[^kawaharazuka2025]).*

![Cosmos Policy model architecture](../notes/assets/cosmos-policy.png)

*Figure 2. Cosmos Policy (row 8 of Table 1), fine-tuning a video Diffusion Transformer
(`Cosmos-Predict2-2B`) to denoise actions, future observations, and value estimates together (source:
Figure 1 of Kim et al.[^kim2026]).*

<div class="wide-table">

| Name | Representative Model | Input Shape | Output Shape | Output Meaning | Reported Inference Config |
| --- | --- | --- | --- | --- | --- |
| **(1) Transformer + Discrete Action Token** | **RT-1** (2022)[^brohan2022]<br>`35M` total (`19M` 8-layer Transformer) | `6 × 300×300×3` RGB history (1 cam) + text (USE → FiLM-EfficientNet-B3 → TokenLearner: `48` tokens) | `(11,)` discrete IDs (`256` bins/dim; `3` mode bins) | Single-step mobile manipulator: 7-Degrees-of-Freedom (DoF) arm + 3-DoF base (`x, y, yaw`) + mode (`arm / base / terminate`) | Closed-loop **3 Hz** (`280 ms` pacing, `<100 ms` budget); causal decode of `11` tokens; reuses TokenLearner tokens across windows (`1.7×` speedup) |
| **(2) Transformer + Diffusion Action Head** | **Octo** (2024)[^octo2024]<br>`27M` Small / `93M` Base + frozen `111M` `t5-base` | 1–2 RGB cams × `2` frames: 3rd-person `(2, 256, 256, 3)`, wrist `(2, 128, 128, 3)` + `16` T5 tokens / goal img | `(H, D)` continuous; default `(4, 7)` (e.g., `(64, 14)` ALOHA) | Continuous chunk: `4` steps × (6-DoF delta End-Effector (EEF) pose + gripper `0/+1`) | `1` Transformer pass → **20 DDPM** steps (cosine schedule) in 3-layer MLP (`hidden=256`); receding horizon (5–15 Hz); JAX |
| **(3) Diffusion Transformer (DiT)** | **RDT-1B** (2024)[^liu2024]<br>`1.2B` DiT + frozen SigLIP & T5-XXL | `3` RGB cams × `2` frames `(2, 3, 384, 384, 3)` + T5-XXL (`4096`-d) + proprio `z_t` (`128`-d + mask) + freq `c` + step `k` | `(64, 128)` continuous (masked to active robot dims, e.g., 14-D) | `64`-step continuous bimanual/single-arm trajectory in unified `128`-D physical space (joints, EEF, grippers, base) | **5 DPM-Solver++** steps through full `1.2B` DiT (alternating cross-attn to frozen SigLIP & T5-XXL); **6 chunks/s** (~381 actions/s) on **RTX 4090** |
| **(4) VLM + Discrete Action Token** | **OpenVLA** (2024)[^kim2024]<br>`7B` (SigLIP + DINOv2 + Llama 2 7B) | Single 3rd-person RGB `(224, 224, 3)` + Llama text prompt (no proprioception) | `(7,)` discrete IDs (`256` vocab bins → quantile unnorm) | Single-step 7-DoF single-arm delta EEF (`Δx, Δy, Δz, Δθ` + gripper) | **1 prefill + 7 autoregressive decode steps**; `bfloat16` (~15 GB VRAM); **~6 Hz** eager PyTorch on **RTX 4090** (remote server) |
| **(5) VLM + Diffusion Action Head** | **Diffusion-VLA** (2024)[^wen2024]<br>`Qwen2-VL` `2B/7B/72B` + Diffusion Policy head | `3` RGB cams (2 external + 1 wrist, shared SigLIP) + text prompt *(px res not in paper)* | Reasoning text tokens + continuous chunk `(H, D)` via per-robot MLP *(`H` not in paper)* | Self-generated subtask reasoning (injected via Feature-wise Linear Modulation (FiLM)) + joint-space trajectory | VLM generates reasoning + conditioning → Diffusion Policy head *(steps not in paper)*; `bfloat16` (8/4-bit degrades); **82 Hz (2B) / 42 Hz (7B)** on **A6000** w/ vLLM (`74 / 30 Hz` w/o) |
| **(6) VLM + Flow Matching Action Head** | **π₀** (2024)[^black2024]<br>`3.3B` (PaliGemma `3B` + `300M` MoE Action Expert) | `2–3` RGB cams (missing masked) + text prompt + proprio `q_t` `(18,)` (joint/gripper config, zero-padded) | `(50, 18)` continuous (`H=50`, zero-padded: 7–8-D arm, 14-D bimanual, 16–17-D mobile) | `50`-step continuous joint/base/gripper trajectory across single-arm, bimanual, and mobile robots | `1` VLM + `q_t` pass (**Key-Value (KV)-cached**) → **10 forward Euler** steps (`δ=0.1`) in `300M` expert; **73 ms** on-board (**86 ms** Wi-Fi) on **RTX 4090**; open-loop (re-infer every 16 @ 20 Hz / 25 @ 50 Hz) |
| **(7) VLM + Diffusion Transformer** | **GR00T N1** (2025)[^bjorck2025]<br>`2.2B` (Eagle-2 `1.34B` + DiT `~860M`) | `1+` RGB cams `(224, 224, 3)` (`64` pixel-shuffled tokens/frame) + text + per-embodiment proprio `q_t` | `(16, D_emb)` continuous (`H=16`, variable `D` via per-embodiment MLP) | `16`-step continuous motor actions (joints/rotations or EEF poses for whole-body Inverse Kinematics (IK)) | `1` Eagle-2 pass (**12th-layer** features, ~10 Hz) → **4 forward Euler** steps in cross-/self-attn DiT (up to 120 Hz); **63.9 ms** / chunk in `bfloat16` on **NVIDIA L40** |
| **(8) World Action Model (Video Diffusion)** | **Cosmos Policy** (2026)[^kim2026]<br>`2B` (`Cosmos-Predict2-2B` DiT + Wan2.1 VAE + T5-XXL) | `2–3` RGB cams → Wan2.1 spatiotemporal Variational Autoencoder (VAE) (`16`-ch latents) + T5-XXL text + proprio `q_t` duplicated into latent frames (`11` total latent frames for 3 cams) | Denoised latent frames → `(H, D)` chunk (`(50, 14)` ALOHA, `(16, D)` LIBERO, `(32, D)` RoboCasa) + future obs latents + scalar value `V(s')` | Continuous joint/EEF action chunk (e.g., `50` steps = 2 s @ 25 Hz on ALOHA) + predicted future state & expected reward `V(s')` *(no VAE decode needed for actions/value)* | **5 EDM** denoising steps (**610 ms** on `1× H100`, LIBERO/RoboCasa) or **10 steps** (**950 ms** on `1× H100`, ALOHA; **160 ms** w/ 1-step ablation); executes full chunk open-loop; optional best-of-8 planning takes **4.9 s** on `8× H100` |

</div>

*Table 1. Eight representative VLA and WAM architectures compared by inputs, outputs, and reported
inference configurations.*

*(Note: Kawaharazuka et al.[^kawaharazuka2025] list π₀ in category (6) as a flow-matching "action
head." Architecturally, its `300M` action expert shares self-attention across all 18 Transformer
layers with the Vision-Language Model (VLM) backbone instead of sitting on top of the final layer.
Row (8) extends the seven families in Figure 1 to the 2026 WAM paradigm, matching Figure 5(3) of the
survey.)*

### Outputs converge on continuous action chunks `(H, D)`

Across Table 1, model outputs show the strongest convergence. Almost every modern policy returns a
continuous **action chunk** of shape `(H, D)`: `H` future timesteps by `D` action dimensions.

- **Single-step discrete binning is fading out.** Early models like RT-1[^brohan2022] and base
  OpenVLA[^kim2024] quantize one control step into 256 bins per dimension. That hurts precision on
  dexterous tasks and caps control rates around 3–6 Hz. Recent models all output continuous `(H, D)`
  chunks instead: π₀[^black2024], RDT-1B[^liu2024], GR00T N1[^bjorck2025], Diffusion-VLA[^wen2024],
  OpenVLA-OFT[^kim2025] (which replaces OpenVLA's discrete decoding with parallel chunk prediction),
  and Cosmos Policy[^kim2026].
- **Modern discrete and hybrid models still expose `(H, D)`.** FAST[^pertsch2025] compresses an
  `(H, D)` trajectory into discrete tokens using a Discrete Cosine Transform (DCT) and Byte Pair
  Encoding (BPE), then decodes it back into a continuous chunk. π₀.₅[^pi05_2025] trains with both
  FAST tokens and a flow-matching expert. At inference time, it optionally decodes subtask text
  autoregressively while the flow-matching expert generates the `(H, D)` chunk.
- **Dimension `D` and auxiliary outputs still vary.** Different robots have different joints, so
  models pack `D` in different ways. Some zero-pad to a fixed maximum (`18` in π₀). Others map into
  a shared physical vector (`128` in RDT-1B), swap per-robot output heads (Octo, Diffusion-VLA,
  GR00T N1), or pack actions into video latent frames (Cosmos Policy). A few models also return
  optional extras: subtask reasoning text (Diffusion-VLA, π₀.₅) or predicted future frames and value
  scores `V(s')` for test-time planning (Cosmos Policy).

### Inputs agree on modalities, not on tensors

Inputs look uniform at the logical level, yet remain messy at the tensor level.

- **Three standard modalities.** Most modern policies (rows 3 and 5–8) take the same three inputs:
  multi-view RGB cameras, a text instruction, and current **proprioception** `q_t`. Camera setups
  usually have 2–3 views, with missing views masked. Proprioception is the robot's internal body
  state, such as joint angles, gripper width, or End-Effector pose. Only earlier baselines like RT-1
  and base OpenVLA skip `q_t`.
- **Heterogeneous tensor shapes.** Camera count, image resolution (`128 × 128` up to `384 × 384`),
  visual tokenizers (ViT patches, pixel-shuffle, TokenLearner, or 3D VAE latents), and `q_t` packing
  all differ across models.
- **Observation history actually shrank.** You might expect newer models to take longer video
  history. In VLM-based policies, the opposite happened. RT-1 used 6 frames and Octo and RDT-1B used
  2 frames. Yet OpenVLA, Diffusion-VLA, π₀, GR00T N1, and Cosmos Policy all take **1 current frame
  per camera**. Single-frame input avoids multiplying VLM prefill tokens by the history length. It
  also prevents imitation-learning shortcuts from past motion. Even in 2026 WAMs, "video" mostly
  means a video-pretrained backbone predicting *future* frames. DreamZero[^ye2026] feeds multi-frame
  history autoregressively through a KV cache. Cosmos Policy still takes only the current frame, and
  uses the time axis to pack cameras, `q_t`, actions, and future latents into one sequence.

### Inference configs split into four buckets

In LLM serving, most knobs are uniform per-request parameters (`temperature`, `top_p`, `max_tokens`).
Robotics settings do not all belong in the request. They split into four buckets by where they live
and which models support them:

1. **Client-side control settings.** Control frequency (Hz), execution horizon (`n_exec ≤ H`, the
   number of chunk steps run before re-querying), and temporal ensembling belong on the robot
   client. They control how the robot plays back chunks over time, not how the server runs one
   forward pass.
2. **A small universal request core.** Across modern continuous-action policies (rows 2, 3, and
   5–8), only a few per-request knobs generalize:
   - `num_inference_steps` (`K`): the number of denoising or flow-matching steps (`1`–`20`). It is
     the main lever trading latency for accuracy.
   - `seed` (or explicit initial `noise`): makes stochastic sampling deterministic and replayable.
   - Real-time controls: candidate count (`num_candidates`), a staleness budget
     (`deadline_ms`, since an expired action is worse than a dropped call), and optional episode
     state (`session_id`, `reset`) for streaming policies like DreamZero.
3. **Checkpoint-fixed metadata.** Action horizon `H`, action dimension `D`, and camera layouts are
   fixed at training time. So are solver schedules, such as DDPM cosine, DPM-Solver++, forward
   Euler, or Cosmos Policy's tuned EDM noise bounds (`σ_min = 4, σ_max = 80`). The server should
   advertise these as read-only metadata instead of accepting fragile overrides per request. Because
   shapes change per checkpoint, a shared robotics client cannot use an LLM-style static schema. It
   must discover and validate shapes at handshake time before moving a robot.
4. **Model-specific extensions (capability-gated).** Several important knobs apply only to specific
   families. Unsupported options must fail loudly, because silent fallback can cause unsafe robot
   motion:
   - **Real-Time Chunking (RTC) guidance:** conditions the next chunk on the unexecuted tail of the
     previous chunk and the measured `inference_delay`[^black2025rtc]. Wire schemas still diverge
     across runtimes. SGLang passes `parameters.rtc_guidance` (`actions` and `inference_delay` in
     control steps) for π₀.₅[^sglang_pi05]. Training-time RTC instead passes a committed action
     prefix directly into the observation[^black2025rtctrain].
   - **Classifier-Free Guidance (CFG):** used by video-diffusion WAMs such as DreamZero[^ye2026]
     (CFG on video, conditional-only on actions[^vllm_dreamzero]) and FLUX 3 Action[^sglang_flux3]
     (separate video and action guidance scales). Base flow-matching VLAs such as π₀[^black2024] and
     GR00T N1[^bjorck2025] do not use CFG. Cosmos Policy[^kim2026] does not expose CFG in its policy
     config either.
   - **Auxiliary modes:** subtask reasoning generation in Diffusion-VLA[^wen2024] and
     π₀.₅[^pi05_2025], and Cosmos Policy's[^kim2026] switch between direct-policy mode and
     best-of-`N` planning with predicted future frames and values `V(s')`.

The takeaway is mixed but clear. Model internals keep changing, yet the core serving boundary is
stable enough for a shared engine. Still, handling model-specific knobs remains a hard product
question. Expose too many as first-class fields and the shared contract fragments. Push them into
untyped extension bags and clients lose safety and portability.

## Shared serving problems across models

## When a robotics inference engine pays off—and its limits

## How SGLang and vLLM-Omni approach this today

## References

[^kawaharazuka2025]: Kawaharazuka, K., Oh, J., Yamada, J., Posner, I., & Zhu, Y. (2025). *Vision-Language-Action Models for Robotics: A Review Towards Real-World Applications*. [arXiv:2510.07077v1](https://arxiv.org/abs/2510.07077v1).

[^brohan2022]: Brohan, A., Brown, N., Carbajal, J., et al. (2022). *RT-1: Robotics Transformer for Real-World Control at Scale*. [arXiv:2212.06817](https://arxiv.org/abs/2212.06817).

[^octo2024]: Octo Model Team, Ghosh, D., Walke, H., et al. (2024). *Octo: An Open-Source Generalist Robot Policy*. [arXiv:2405.12213](https://arxiv.org/abs/2405.12213).

[^liu2024]: Liu, S., Wu, L., Li, B., et al. (2024). *RDT-1B: A Diffusion Foundation Model for Bimanual Manipulation*. [arXiv:2410.07864](https://arxiv.org/abs/2410.07864).

[^kim2024]: Kim, M. J., Pertsch, K., Karamcheti, S., et al. (2024). *OpenVLA: An Open-Source Vision-Language-Action Model*. [arXiv:2406.09246](https://arxiv.org/abs/2406.09246).

[^wen2024]: Wen, J., Zhu, Y., Zhu, M., et al. (2024). *Diffusion-VLA: Generalizable and Interpretable Robot Foundation Model via Self-Generated Reasoning*. [arXiv:2412.03293](https://arxiv.org/abs/2412.03293).

[^black2024]: Black, K., Brown, N., Driess, D., et al. (2024). *π₀: A Vision-Language-Action Flow Model for General Robot Control*. [arXiv:2410.24164](https://arxiv.org/abs/2410.24164).

[^bjorck2025]: NVIDIA, Bjorck, J., Castañeda, F., et al. (2025). *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots*. [arXiv:2503.14734](https://arxiv.org/abs/2503.14734).

[^kim2025]: Kim, M. J., Finn, C., & Liang, P. (2025). *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* (OpenVLA-OFT). [arXiv:2502.19645](https://arxiv.org/abs/2502.19645).

[^pertsch2025]: Pertsch, K., Stachowicz, K., Ichter, B., et al. (2025). *FAST: Efficient Action Tokenization for Vision-Language-Action Models*. [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).

[^pi05_2025]: Physical Intelligence, Black, K., Brown, N., et al. (2025). *π₀.₅: a Vision-Language-Action Model with Open-World Generalization*. [arXiv:2504.16054](https://arxiv.org/abs/2504.16054).

[^kim2026]: Kim, M. J., Gao, Y., Lin, T.-Y., et al. (2026). *Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning*. [arXiv:2601.16163](https://arxiv.org/abs/2601.16163).

[^ye2026]: Ye, S., Ge, Y., Zheng, K., et al. (2026). *World Action Models are Zero-shot Policies* (DreamZero). [arXiv:2602.15922](https://arxiv.org/abs/2602.15922).

[^black2025rtc]: Black, K., Galliker, M. Y., & Levine, S. (2025). *Real-Time Execution of Action Chunking Flow Policies*. [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).

[^black2025rtctrain]: Black, K., Ren, A. Z., Equi, M., & Levine, S. (2025). *Training-Time Action Conditioning for Efficient Real-Time Chunking*. [arXiv:2512.05964](https://arxiv.org/abs/2512.05964).

[^sglang_pi05]: SGLang Documentation. *Pi0.5 Action Request Schema & RTC Guidance*. [docs.sglang.io/cookbook/diffusion/OpenPI/Pi0.5](https://docs.sglang.io/cookbook/diffusion/OpenPI/Pi0.5).

[^vllm_dreamzero]: vLLM-Omni `DreamZeroPipeline.combine_cfg_noise` ([`pipeline_dreamzero.py`](https://github.com/vllm-project/vllm-omni/blob/bb973cb1/vllm_omni/diffusion/models/dreamzero/pipeline_dreamzero.py)).

[^sglang_flux3]: SGLang Documentation. *FLUX 3 Action*. [docs.sglang.io/cookbook/diffusion/FLUX/FLUX-3-Action](https://docs.sglang.io/cookbook/diffusion/FLUX/FLUX-3-Action).
