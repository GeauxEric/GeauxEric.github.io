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
engine for modern robot policies. Their target includes Vision-Language-Action (VLA) models, which
map camera images and text directly to motor commands. It also includes video-based World Action
Models (WAMs).

From my work in robotics and autonomous driving, that goal surprised me. Robotics has always been
fragmented. Sensors, robot hardware, control loops, and deployment stacks vary widely across
projects. Large Language Models (LLMs) share one input-output schema—tokens in, tokens out—and one
autoregressive decode loop. A general inference engine makes obvious sense there. Robot policies
have never looked that uniform. I dug into recent VLA and WAM papers to catch up. I also read the
SGLang and vLLM-Omni roadmaps to see if a shared engine holds up.

Here is what I found:

- <span id="interfaces-are-converging" class="point-anchor">**Interfaces are converging.**<a class="point-link" href="#interfaces-are-converging" aria-label="Permalink">#</a></span>
  Model internals still vary widely. Yet inputs, outputs, and configs are settling down. Most take
  cameras, text, and state, and emit an *action chunk* (a short sequence of future commands).
- <span id="weaker-than-llms" class="point-anchor">**The case is weaker than for LLMs—and KV reuse works differently.**<a class="point-link" href="#weaker-than-llms" aria-label="Permalink">#</a></span>
  LLMs share one token-in, token-out interface, one decode loop, and fixed conversation prefixes
  that reuse attention Key-Value (KV) caches across turns. On a moving robot, camera frames change
  every tick and break standard prefix caching; policies also vary much more in inputs, internals,
  and real-time constraints.
- <span id="shared-engine-pays-off" class="point-anchor">**A shared engine still pays off.**<a class="point-link" href="#shared-engine-pays-off" aria-label="Permalink">#</a></span>
  Different policies hit the same serving problems: dual-rate control, deadlines, batching, and
  episode state. Building those pieces once lets teams swap new models without rewriting robot code.
  It also handles multi-GPU policies, multi-robot setups, parallel simulators, and online
  Reinforcement Learning (RL).
- <span id="deployment-limits" class="point-anchor">**Not every deployment can share a server.**<a class="point-link" href="#deployment-limits" aria-label="Permalink">#</a></span>
  A shared engine shines when serving many robots concurrently. A single robot running on its own
  GPU only ever runs at batch size 1. Mobile or field robots also cannot rely on a remote server for
  fast control when the network drops.

The rest of the post has four parts. First, it compares eight representative VLA and WAM
architectures. Next, it covers the serving problems shared across models. Then it draws the line
between single-robot runtimes and shared servers, along with where centralized serving does not fit.
Finally, it looks at how SGLang and vLLM-Omni approach this today.

## Eight representative VLA and WAM architectures

To see whether a shared inference engine makes sense, we first need to compare the models it would
serve. Kawaharazuka et al.[^kawaharazuka2025] reviewed VLA architectures and design trade-offs. Here
I focus on serving interfaces: each model's **inputs**, **outputs**, and **inference
configuration**.

I follow the seven sensorimotor VLA families from Kawaharazuka et al.[^kawaharazuka2025] (Figure 1),
several of which build on pretrained Vision-Language Models (VLMs), and add an eighth: the 2026
World Action Model (WAM) family, represented by Cosmos Policy[^kim2026] (Figure 2). A WAM adapts a
pretrained video-diffusion model to generate robot actions alongside future video frames. All model
sizes, speeds, and hardware figures in Table 1 come from each paper's reported numbers.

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
| **(6) VLM + Flow Matching Action Head** | **π₀** (2024)[^black2024]<br>`3.3B` (PaliGemma `3B` + `300M` MoE Action Expert) | `2–3` RGB cams (missing masked) + text prompt + proprio `q_t` `(18,)` (joint/gripper config, zero-padded) | `(50, 18)` continuous (`H=50`, zero-padded: 7–8-D arm, 14-D bimanual, 16–17-D mobile) | `50`-step continuous joint/base/gripper trajectory across single-arm, bimanual, and mobile robots | `1` VLM + `q_t` pass (**KV-cached**) → **10 forward Euler** steps (`δ=0.1`) in `300M` expert; **73 ms** on-board (**86 ms** Wi-Fi) on **RTX 4090**; open-loop (re-infer every 16 @ 20 Hz / 25 @ 50 Hz) |
| **(7) VLM + Diffusion Transformer** | **GR00T N1** (2025)[^bjorck2025]<br>`2.2B` (Eagle-2 `1.34B` + DiT `~860M`) | `1+` RGB cams `(224, 224, 3)` (`64` pixel-shuffled tokens/frame) + text + per-embodiment proprio `q_t` | `(16, D_emb)` continuous (`H=16`, variable `D` via per-embodiment MLP) | `16`-step continuous motor actions (joints/rotations or EEF poses for whole-body Inverse Kinematics (IK)) | `1` Eagle-2 pass (**12th-layer** features, ~10 Hz) → **4 forward Euler** steps in cross-/self-attn DiT (up to 120 Hz); **63.9 ms** / chunk in `bfloat16` on **NVIDIA L40** |
| **(8) World Action Model (Video Diffusion)** | **Cosmos Policy** (2026)[^kim2026]<br>`2B` (`Cosmos-Predict2-2B` DiT + Wan2.1 VAE + T5-XXL) | `2–3` RGB cams → Wan2.1 spatiotemporal Variational Autoencoder (VAE) (`16`-ch latents) + T5-XXL text + proprio `q_t` duplicated into latent frames (`11` total latent frames for 3 cams) | Denoised latent frames → `(H, D)` chunk (`(50, 14)` ALOHA, `(16, D)` LIBERO, `(32, D)` RoboCasa) + future obs latents + scalar value `V(s')` | Continuous joint/EEF action chunk (e.g., `50` steps = 2 s @ 25 Hz on ALOHA) + predicted future state & expected reward `V(s')` *(no VAE decode needed for actions/value)* | **5 EDM** denoising steps (**610 ms** on `1× H100`, LIBERO/RoboCasa) or **10 steps** (**950 ms** on `1× H100`, ALOHA; **160 ms** w/ 1-step ablation); executes full chunk open-loop; optional best-of-8 planning takes **4.9 s** on `8× H100` |

</div>

*Table 1. Eight representative VLA and WAM architectures compared by inputs, outputs, and reported
inference configurations.*

*(Note: Kawaharazuka et al.[^kawaharazuka2025] list π₀ in category (6) as a flow-matching "action
head." Architecturally, its `300M` action expert shares self-attention across all 18 Transformer
layers with the VLM backbone instead of sitting on top of the final layer. Row (8) extends the seven
families in Figure 1 to the 2026 WAM paradigm, matching Figure 5(3) of the survey.)*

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
  history autoregressively through a KV cache. Cosmos Policy still takes only the
  current frame, and uses the time axis to pack cameras, `q_t`, actions, and future latents into one
  sequence.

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
   - `num_inference_steps`: the number of denoising or flow-matching steps (`1`–`20`). It is the
     main lever trading latency for accuracy.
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

Converging interfaces are only half the story. Even when the eight families in Table 1 differ in
backbone and action head, production deployments keep hitting the same core serving problems—starting
with how KV cache reuse breaks down compared to LLM chat. Solving these problems once
inside a shared engine keeps teams from rebuilding the same plumbing for every new policy.

### How KV reuse differs from LLM chat

In LLM chat serving, KV cache reuse happens across turns because earlier conversation tokens never
change. A moving robot breaks that assumption: fresh camera frames arrive on every control tick,
invalidating standard cross-turn prefix caching. Robotics engines instead rely on four distinct KV
and embedding reuse patterns depending on the model architecture.

- **Why standard prefix caching breaks on joint VLM backbones:** In models with bidirectional
  vision-language prefixes—such as π₀[^black2024] and π₀.₅[^pi05_2025]—every prefix token attends to
  the camera image tokens. Even when the text instruction stays identical across an entire episode,
  changing a camera frame invalidates the whole prefix KV cache. Cross-tick prefix caching is
  limited to exact `(image, prompt)` matches (which rarely occur on a moving robot).
- **Intra-tick reuse across denoising steps:** Instead of reusing KV across ticks, single-pass VLAs
  compute the VLM prefix KV once per control call and read it across every action denoising step
  (for example, all 10 flow-matching steps in π₀.₅). That reuse works because the VLM prefix never
  attends to the noisy action tokens (Figure 3). Any attention back from the prefix would force
  re-running the full VLM on every denoising step; unidirectional masking keeps prefix KV tensors
  fixed for the whole loop.
- **Cross-stage handoff across ticks (S2 → S1):** Dual-system policies run a heavy VLM backbone less
  often and hand off its KV cache or intermediate hidden states to a fast action policy, reusing one
  scene representation across multiple motor control ticks (covered next).
- **Episode sliding-window KV for causal world models:** Causal video WAMs keep two things stable
  across ticks: immutable past frames' KV (in a sliding window, much like earlier turns in an LLM
  chat) and write-once text cross-attention KV. Each new tick appends only the newest frame.
  vLLM-Omni's `ARDiffusionEngine` runs DreamZero[^ye2026] on vLLM's paged `KVCacheManager` with
  frame-granular blocks and memoized gathers, matching the removed model-local path bit-for-bit on
  an H200[^vllmomni4534].
- **Decoupled text-embedding caching:** Models with a standalone text encoder—such as the frozen
  T5-XXL encoder in RDT-1B[^liu2024] and Cosmos Policy[^kim2026]—encode the prompt independently of
  camera frames. The engine can cache those text embeddings across hundreds of consecutive ticks of
  the same task even as camera images change every frame.

<img src="../notes/assets/pi05-attention-mask.png" alt="π₀.₅ unidirectional block attention mask" width="480" />

*Figure 3. Unidirectional block attention mask in π₀.₅ (source: Figure 18 of Physical Intelligence
et al.[^pi05_2025]). Because prefix tokens (`Image`, `Prompt`, `State`) attend bidirectionally to
each other, changing a camera frame invalidates cross-tick prefix reuse. Yet because the prefix
never attends to `Action Expert Embeddings` (pale top-right block), the engine computes prefix KV
once per tick and reuses it across every denoising step (dark bottom-left block).*

### Dual-rate control and cross-stage KV handoff (S0 / S1 / S2)

Modern VLM-based VLAs—such as π₀, π₀.₅, GR00T N1, and Alpamayo 2—are converging on a dual-rate
design (Figure 4). A slow VLM backbone (S2) feeds a fast action policy (S1), sitting on top of local
motor control (S0). Monolithic video-diffusion WAMs such as Cosmos Policy and DreamZero still run as
a single model. Wherever S2 and S1 split across stages, managing the KV or latent handoff between
them becomes a shared engine problem.

```mermaid
flowchart LR
    subgraph Robot["Robot (Local)"]
        S0["S0 · 50–1000 Hz<br/>Motor / PID loop"]
    end

    subgraph Engine["Inference Engine"]
        direction TB
        S2["S2 · 0.5–5 s<br/>Slow VLM"]
        S1["S1 · 10–100 ms<br/>Fast action policy"]
        S2 -- "KV / latent handoff" --> S1
    end

    S0 -- "obs + state" --> S1
    S1 -- "action chunk (H, D)" --> S0
```

*Figure 4. Three-tier robot serving loop: a hard-real-time local motor controller (S0), a fast
visuomotor policy (S1), and a slower reasoning backbone (S2).*

- **Three control tiers:** **System 0 (S0)** is the hard-real-time local motor controller—usually a
  Proportional-Integral-Derivative (PID) loop running at 50–1000 Hz. S0 always stays on the robot,
  never on a remote GPU server. **System 1 (S1)** is the fast visuomotor policy (10–100 ms per
  chunk) emitting `(H, D)` action trajectories. **System 2 (S2)** is a heavier VLM or reasoning
  backbone (0.5–5 s) that interprets instructions and scene changes to guide S1.
- **What S2 hands off to S1:** In cross-attention models like GR00T N1[^bjorck2025], S2 hands off
  intermediate hidden states (its 12th-layer features) to S1. In shared-attention VLAs like
  π₀[^black2024], π₀.₅[^pi05_2025], and Alpamayo 2[^alpamayo2], S2 hands off per-layer KV caches
  instead, relying on the unidirectional attention mask in Figure 3.
- **What breaks when S2 and S1 split across stages:** Splitting them lets S2 use an LLM engine's
  paged attention and continuous batching while S1 batches action denoising. Across separate
  processes or GPUs, KV handoff is no longer a local pointer. The engine needs zero-copy GPU
  transfer (over NVLink or Remote Direct Memory Access (RDMA)), contiguous gathering of paged KV
  blocks, and lease tracking so S2 never evicts KV while S1 is still denoising.
- **Where open-source engines stand:** vLLM-Omni already runs synchronous two-stage KV handoff for
  Alpamayo 2 Super (`Qwen3-VL` → `NixlConnector` → trajectory expert)[^alpamayo2_vllm]. Fully
  asynchronous dual-rate S2 + S1—where S1 reads the latest S2 latent without waiting—remains on the
  SGLang roadmap[^sglang53203].

### Real-time deadlines and Real-Time Chunking (RTC)

Real-time robot control treats stale actions as failures, not minor delays. Two engine mechanisms
handle that: earliest-deadline-first scheduling drops expired requests before GPU work starts, and
RTC keeps robot motion smooth across variable latency.

- **Deadline scheduling and expiry drops:** Standard First-In-First-Out (FIFO) queues hurt
  multi-robot serving. An already-late request still consumes a GPU slot ahead of a robot that could
  finish on time. With earliest-deadline-first scheduling, each request carries a relative latency
  budget (`deadline_ms`). The scheduler runs whichever deadline expires soonest and drops expired
  requests *before* launching GPU work. Acting on stale camera frames is worse than letting S0 hold
  or fall back. SGLang PR #53459[^sglang53459] reports a sharp gap on one RTX A6000 running
  `lerobot/pi05_libero_base` (10 steps, batch up to 4, mixed 1 s and 5 s budgets at 12 req/s). Under
  that load, FIFO met only 49.5% of 1 s deadlines (seed 0), while deadline scheduling met 98.5%.
- **Real-Time Chunking (RTC)[^black2025rtc]:** Without RTC, an action-chunking policy either pauses
  between chunks or overlaps execution blindly. Blind overlap risks jerky motion when a multimodal
  policy switches modes mid-trajectory under network or batching jitter. RTC keeps executing the
  unexecuted tail of the previous chunk (`inference_delay` steps) while conditioning the next chunk
  on those in-flight actions. It belongs in the engine for three reasons:
  1. *Model-agnostic bookkeeping:* tracking remaining rows in a local chunk buffer, measuring
     `inference_delay`, and splicing replies works the same for any `(H, D)` policy.
  2. *Reusable inference-time guidance:* velocity-step guidance wraps flow-matching policies without
     retraining, across models such as π₀[^black2024], π₀.₅[^pi05_2025], GR00T N1[^bjorck2025], and
     LingBot-VLA-2.0[^lingbotvla2].
  3. *Runtime integration:* making RTC coexist with dynamic batching, CUDA graphs (which replay a
     captured sequence of small GPU kernels in one CPU launch), and deadline scheduling is a
     serving-engine problem, not a model-architecture problem.
  *(Caveat: RTC does not apply to discrete autoregressive policies such as RT-1 or base OpenVLA.
  Training-time RTC[^black2025rtctrain] and video-latent WAMs such as Cosmos Policy[^kim2026] still
  need a thin model-specific adapter.)*

### Heterogeneous continuous batching (ragged prefixes & step segmentation)

Robots in a fleet arrive asynchronously with different task instructions, active camera counts, and
denoising step counts. Two engine techniques bring LLM-style continuous batching to action
denoising:

- **Ragged-prefix action denoising:** In a naive grouped batch, concurrent robots have different
  prefix lengths because of different instructions, active camera masks, or reasoning lengths.
  Padding every row to the longest prefix wastes compute on masked attention and breaks fixed-shape
  CUDA graph reuse. Packing each request's valid prefix KV tokens—without padding or masked
  cameras—into a fixed-stride buffer solves both issues. Variable-length FlashAttention then runs
  with **one CUDA graph per batch size**, regardless of prefix lengths. SGLang PR
  #53801[^sglang53801] reports the payoff on one RTX 5090 running `lerobot/pi05_base` (10 steps,
  where π₀.₅ also serializes robot state into the prompt). Batch-8 denoising dropped from `57.1 ms`
  to `43.6 ms`, and 4-robot closed-loop throughput rose from `19.2` to `22.0 req/s`.
- **Step-segmented scheduling:** Instead of holding fast requests behind slow ones, the scheduler
  advances a batch only to its nearest completion boundary (`min(remaining)` steps). Each request
  keeps its own timestep grid and step size. A 4-step request returns at step 4. Meanwhile, a
  10-step request re-queues its intermediate flow state—preserving its deadline—to batch with
  new arrivals.

### Episode session state and failure isolation

Stateful policies—such as causal world models retaining sliding-window KV caches or policies storing
recent visual and action history—keep mutable state across control ticks. The engine needs to manage
these episode sessions so memory stays bounded and failed calls never corrupt an active run.

- **Session lifecycles and memory caps:** Each robot episode needs a scoped session with Least
  Recently Used (LRU) eviction and a hard GPU memory cap so idle or disconnected robots cannot
  exhaust VRAM.
- **Safe failure handling:** A dropped frame, timeout, or runtime error mid-episode must leave
  active session state clean. SGLang PR #57572[^sglang57572] implements **commit-after-success**
  sessions with a configurable GPU byte budget (for Praxis-1), leaving the last committed state
  intact for retry on failure. vLLM-Omni's `ARDiffusionModelRunner` enforces LRU eviction and
  releases the session cleanly on forward exceptions[^vllmomni4534].

### Binary control transport and inherited LLM/diffusion primitives

Robotics requires a binary control protocol instead of JSON over HTTP. Most execution optimizations
underneath, however, already exist in LLM and diffusion engines—which is why teams extend them
rather than building from scratch.

- **Binary wire protocol:** Text LLMs exchange JSON over HTTP. A 10–50 Hz robot control loop moves
  multi-camera frames, float state vectors, and dense `(H, D)` arrays on every tick. Binary
  MessagePack + NumPy codecs over persistent WebSockets, bounded image decoding, and handshake
  metadata cut serialization overhead. They also catch sensor and joint mismatches before moving
  hardware.
- **Primitives inherited from LLM and diffusion engines:** CUDA graphs, FP8 and INT8 quantization,
  Tensor / Sequence / CFG parallelism, diffusion step caching (such as TeaCache and
  Cache-DiT[^vllmomni_accel]), observability, and live weight updates for online RL
  (`WeightsUpdater` in SGLang[^sglang_weights]; opt-in weight transfer in
  vLLM-Omni[^vllmomni_weights]) are not unique to robotics. They already exist at the multimodal
  engine layer, though individual robot pipelines still opt in gradually. Inheriting them is why
  teams extend SGLang or vLLM-Omni instead of building a standalone robotics engine from scratch.

### What belongs in the engine vs. each model

Table 2 summarizes the boundary across four serving layers: what a shared engine can build once,
versus what stays inside each model's own adapter.

| Layer | Reusable Across Models (Engine) | Stays Model-Specific (Policy / Processor) |
| --- | --- | --- |
| **Transport & contract** | Binary MessagePack + NumPy codecs, persistent WebSockets / HTTP, media decode budgets, handshake metadata, observability | Dataset normalization, camera key layouts, coordinate frames, joint units |
| **Scheduling & batching** | Earliest-deadline-first scheduling, pre-launch expiry drops, ragged-prefix denoising, step-segmented batching | Action horizon `H`, action dim `D`, solver schedules (Euler, DDPM, DPM-Solver++, EDM) |
| **Memory & state** | Cross-stage KV transfer, episode sessions (LRU + VRAM caps), decoupled text-embedding caching, exact-match prefix caching, paged KV for causal WAMs & VLM stages | Model-specific conditioning structure (latent frame injection, cross-attention, FiLM) |
| **Execution & RL loop** *(inherited from LLM / diffusion engines)* | CUDA graphs, FP8 / INT8 quantization, diffusion step caching, Tensor / Sequence / CFG parallelism, live RL weight sync | Model architectures, per-embodiment input/output MLPs, model-specific RTC adapters |

*Table 2. Division of responsibility between a shared robotics inference engine and model-specific
policy code.*

## When a robotics inference engine pays off—and its limits

In LLM serving, every model shares the same token-in, token-out interface and autoregressive decode
loop, so a shared engine pays off almost everywhere. In robotics, a shared engine still pays
off—just in narrower deployments and for different reasons.

- **When a compiled single-model runtime is enough:** A standalone robot running one pinned 2–3B
  policy on its own GPU or System-on-Chip (SoC)—such as an RTX 4090 or Jetson—always runs at batch
  size 1. It gains nothing from server-style queuing or multi-robot batching. A tight compiled edge
  runtime (TensorRT, `torch.compile`, or JAX JIT) avoids Python overhead and garbage-collection
  jitter. It can still use local RTC, intra-request KV caching, and onboard S2/S1 decoupling.
- **When a shared inference engine pays off:**
  1. *Swapping models without rewriting robot code:* Moving from π₀.₅ to GR00T N1 or a newer WAM
     behind one binary serving contract and handshake protocol.
  2. *Multi-stage and multi-GPU policies:* Orchestrating S2-to-S1 KV handoff or serving 2B–14B WAMs
     across GPUs without rebuilding distributed runtimes for each model.
  3. *High-throughput workloads:* Serving multiple robots from one GPU server, running parallel
     simulator evaluations (LIBERO, RoboCasa, ManiSkill), or driving online RL rollouts with live
     weight updates.

### Multi-robot batching: the big win and three limits

Serving many robots concurrently on one GPU makes the shared-engine case sharpest by amortizing GPU
memory bandwidth across the batch. Yet three hardware and physical constraints limit where
centralized serving works.

- **The win—memory-bandwidth amortization:** At batch size 1, lightweight action experts (such as
  π₀'s `300M` expert over 50 tokens or GR00T N1's `860M` DiT over 16 tokens) and autoregressive
  decode steps are bound by High Bandwidth Memory (HBM) bandwidth. For π₀, VLA-Perf reports only 54
  floating-point operations per byte read from memory[^jiang2026]. Each step streams the full weight
  matrix out of GPU memory for a handful of tokens. Batching multiple robots reads those weights
  once per step: on an H100, de Lasa et al. measure only `1.15–1.33×` action-expert latency at batch
  size 4[^delasa2026].
- **Limit 1—batching compute-bound stages hurts latency with almost no throughput gain:**
  Multi-camera vision encoders (2–3 views), VLM prefix backbones, and full video-diffusion backbones
  (such as Cosmos Policy's 11 latent frames for a 3-camera setup[^kim2026]) already saturate compute
  on discrete and datacenter GPUs at batch size 1. In VLA-Perf, π₀'s 3-camera SigLIP encoder and
  Gemma VLM reach 321 and 543 floating-point operations per byte—above the compute-bound threshold
  on RTX 4090, A100, H100, and B100 GPUs[^jiang2026]. In dual-system policies, those heavy stages
  sit in low-rate S2; in single-pass policies like π₀.₅ or Cosmos Policy, they run on every S1
  control call. Batching multiple robots on one GPU then raises latency directly, making vision and
  VLM stages 44–71% of end-to-end time at batch size 4[^delasa2026]. Avoiding that penalty requires
  moving heavy encoding into an asynchronous S2 stage or spreading requests across more GPUs.
- **Limit 2—tiny batch-formation window:** Waiting 20–50 ms to pack a batch works fine for LLM chat.
  Inside a 50–100 ms robot control budget, that wait eats half the budget. Multi-robot servers must
  rely on near-zero-wait opportunistic batching, paired with client-side RTC to absorb jitter.
- **Limit 3—autonomy and network tethering:** Streaming fast S1 motor loops to a remote server
  breaks standalone autonomy. Network jitter, wireless dropouts, and a central single point of
  failure rule out public-cloud S1 for most physical robots.

### Three topologies that work in practice

Because of those limits, centralized serving rarely runs fast motor loops over the public internet.
Instead, it fits three concrete topologies:

- **Local multi-robot setups on a Local Area Network (LAN):** One local GPU server (0.5–2 ms
  round-trip) driving fixed factory, warehouse, kitchen, or lab arms over wired or controlled
  wireless links.
- **Simulation and online RL clusters:** Driving hundreds of parallel simulator rollouts (Isaac Lab,
  LIBERO, RoboCasa, ManiSkill) for evaluation and post-training. Even when the final robot ships
  100% offline onboard, sim and RL clusters are the largest consumers of datacenter policy serving.
- **Hybrid onboard-S1 / offboard-S2:** For mobile, home, or field robots, keeping **S0 + S1
  completely onboard** keeps the robot safe offline. Only an optional heavy **S2** reasoning model
  runs on a local or cloud server, with graceful fallback if the connection drops.

## How SGLang and vLLM-Omni approach this today

As of late December 2026, both major open-source serving projects are extending their multimodal
diffusion runtimes rather than building robotics engines from scratch. Both are converging on binary
MessagePack + NumPy WebSockets, connection-time metadata handshakes, managed episode sessions, and
live weight updates—while making different architectural bets underneath.

- **SGLang (`sglang.multimodal_gen`)[^sglang53203]:** Focuses on a unified action-serving API
  (`/v1/actions/*` plus OpenPI-compatible `/openpi/policy`) over a shared VLA pipeline. It ships
  ragged CUDA-graphed denoising (`#53801`[^sglang53801]), earliest-deadline-first step-segmented
  scheduling (`#53459`[^sglang53459]), engine-level inference-time RTC guidance for
  π₀.₅[^sglang_pi05], commit-after-success episode sessions with GPU byte budgets
  (`#57572`[^sglang57572]), and live weight updates (`WeightsUpdater`[^sglang_weights]). Abstractions
  are still maturing: for example, deadline scheduling and engine-level RTC currently target π₀.₅
  and cannot yet be combined on the same request[^sglang_pi05].
- **vLLM-Omni[^vllmomni1987][^vllmomni6069]:** Focuses on composable multi-stage pipelines and
  direct reuse of vLLM's LLM internals. It runs synchronous two-stage KV handoff over
  `NixlConnector` for Alpamayo 2 Super[^alpamayo2_vllm] and drives vLLM's paged `KVCacheManager`
  inside `ARDiffusionEngine` for DreamZero (`#4534`[^vllmomni4534]). At the serving edge, it keeps
  `WS /v1/realtime/robot/openpi` intentionally thin—validating `policy_server_config` metadata and
  action shapes while leaving image processing, state transforms, and normalization inside each
  model pipeline[^vllmomni6069]. Engine-level RTC is not implemented yet, and diffusion weight
  reload still requires per-pipeline opt-in[^vllmomni_weights].

## Closing thoughts

Coming back to my original skepticism: robotics is still far more fragmented than text LLMs, and a
single robot running one pinned model onboard still belongs on a compiled edge runtime. Yet the
shared ground is real—continuous `(H, D)` action chunks at the boundary, plus dual-rate KV handoff,
deadline scheduling, heterogeneous batching, and episode state underneath. Extending multimodal
engines like SGLang and vLLM-Omni is not about forcing every robot onto a central server. It is
about solving those shared GPU serving problems once so teams can spend their time on policies and
physical hardware instead of plumbing.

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

[^jiang2026]: Jiang, W., Clemons, J., Sankaralingam, K., & Kozyrakis, C. (2026). *How Fast Can I Run My VLA? Demystifying VLA Inference Performance with VLA-Perf*. [arXiv:2602.18397](https://arxiv.org/abs/2602.18397).

[^delasa2026]: de Lasa, S., Mofayezi, M., Pekhimenko, G., & Vijaykumar, N. (2026). *Analysis of Multi-Client Inference Techniques for Vision-Language-Action Models*. IEEE IISWC 2026. [arXiv:2611.26944](https://arxiv.org/abs/2611.26944).

[^sglang_pi05]: SGLang Documentation. *Pi0.5 Action Request Schema & RTC Guidance*. [docs.sglang.io/cookbook/diffusion/OpenPI/Pi0.5](https://docs.sglang.io/cookbook/diffusion/OpenPI/Pi0.5).

[^vllm_dreamzero]: vLLM-Omni `DreamZeroPipeline.combine_cfg_noise` ([`pipeline_dreamzero.py`](https://github.com/vllm-project/vllm-omni/blob/bb973cb1/vllm_omni/diffusion/models/dreamzero/pipeline_dreamzero.py)).

[^sglang_flux3]: SGLang Documentation. *FLUX 3 Action*. [docs.sglang.io/cookbook/diffusion/FLUX/FLUX-3-Action](https://docs.sglang.io/cookbook/diffusion/FLUX/FLUX-3-Action).

[^sglang53203]: SGLang Physical AI / Robotics Roadmap. [sgl-project/sglang#53203](https://github.com/sgl-project/sglang/issues/53203).

[^sglang53459]: SGLang PR #53459: *Schedule segmented Pi0.5 actions by deadline*. [sgl-project/sglang#53459](https://github.com/sgl-project/sglang/pull/53459).

[^sglang53801]: SGLang PR #53801: *Denoise grouped Pi0.5 actions over ragged prefixes*. [sgl-project/sglang#53801](https://github.com/sgl-project/sglang/pull/53801).

[^sglang57572]: SGLang PR #57572: *Commit Praxis sessions only after successful inference*. [sgl-project/sglang#57572](https://github.com/sgl-project/sglang/pull/57572).

[^sglang_weights]: SGLang `multimodal_gen` `WeightsUpdater` ([`weights_updater.py`](https://github.com/sgl-project/sglang/blob/3b26644b/python/sglang/multimodal_gen/runtime/loader/weights_updater.py); rollback & FP8 reload fix in [sgl-project/sglang#55645](https://github.com/sgl-project/sglang/pull/55645)).

[^vllmomni1987]: vLLM-Omni RFC #1987: *World Model Support*. [vllm-project/vllm-omni#1987](https://github.com/vllm-project/vllm-omni/issues/1987).

[^vllmomni6069]: vLLM-Omni RFC #6069: *Robot Policy Serving Contract for VLA Models*. [vllm-project/vllm-omni#6069](https://github.com/vllm-project/vllm-omni/issues/6069).

[^vllmomni4534]: vLLM-Omni PR #4534: *Engine-level paged KV cache management for DreamZero*. [vllm-project/vllm-omni#4534](https://github.com/vllm-project/vllm-omni/pull/4534).

[^vllmomni_accel]: vLLM-Omni Diffusion Acceleration Guide ([`diffusion_acceleration.md`](https://github.com/vllm-project/vllm-omni/blob/d5ddc190/docs/user_guide/diffusion_acceleration.md)).

[^vllmomni_weights]: vLLM-Omni RL Weight Transfer Support ([vllm-project/vllm-omni#7686](https://github.com/vllm-project/vllm-omni/pull/7686); design doc at [`weight_transfer.md`](https://github.com/vllm-project/vllm-omni/blob/72a665bbe8b4fb035baf56516d643b7fd1f6b039/docs/design/feature/weight_transfer.md)).

[^alpamayo2]: NVIDIA. *Alpamayo 2* (model card: [nvidia/Alpamayo2-Super](https://huggingface.co/nvidia/Alpamayo2-Super); reference repo: [NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2)).

[^alpamayo2_vllm]: vLLM-Omni Alpamayo 2 Super two-stage deployment config ([`alpamayo2_super.yaml`](https://github.com/vllm-project/vllm-omni/blob/13e5d6a9b59f33d6d924bc5d097d5c7c5b515e59/vllm_omni/deploy/alpamayo2_super.yaml)) and recipe ([`Alpamayo2-Super-H200.md`](https://github.com/vllm-project/vllm-omni/blob/13e5d6a9b59f33d6d924bc5d097d5c7c5b515e59/recipes/NVIDIA/Alpamayo2-Super-H200.md)).

[^lingbotvla2]: Robbyant. *LingBot-VLA-2.0* (repo: [Robbyant/lingbot-vla-v2](https://github.com/Robbyant/lingbot-vla-v2); model card: [robbyant/lingbot-vla-v2-6b](https://huggingface.co/robbyant/lingbot-vla-v2-6b)).
