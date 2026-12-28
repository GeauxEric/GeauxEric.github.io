# Notes: Representative VLA Architectures

Working notes comparing representative Vision-Language-Action (VLA) and World Action Model (WAM)
architectures from a deployment and serving-infrastructure perspective. *(See
[Vision, LLMs, and Robotics](./vision-llm-robotics) for definitions, historical progression, and
individual model notes.)*

## Architecture comparison

Kawaharazuka et al.[^kawaharazuka2025] already cover model architectures and design trade-offs.
Since our focus is deployment and serving infrastructure for real-world robotic systems, we group
sensorimotor VLA models by the seven architecture families from Figure 4 of the survey—plus the
2026 World Action Model (WAM) family—and compare their **inputs**, **outputs**, and **inference
configurations**.

![Architecture of sensorimotor models for VLA](./assets/vla-architectures.png)

*Figure 4 from Kawaharazuka et al.[^kawaharazuka2025]: seven representative sensorimotor VLA architectures.*

![Cosmos Policy model architecture](./assets/cosmos-policy.png)

*Figure 1 from Kim et al.[^kim2026]: Cosmos Policy (World Action Model, row 8)—fine-tuning a video Diffusion Transformer (`Cosmos-Predict2-2B`) to jointly denoise actions, future states, and values.*

<div class="wide-table">

| Name | Representative Model | Input Shape | Output Shape | Output Meaning | Typical Inference Config |
| --- | --- | --- | --- | --- | --- |
| **(1) Transformer + Discrete Action Token** | **RT-1** (2022)[^brohan2022]<br>`35M` total (`19M` 8-layer Transformer) | `6 × 300×300×3` RGB history (1 cam) + text (USE → FiLM-EfficientNet-B3 → TokenLearner: `48` tokens) | `(11,)` discrete IDs (`256` bins/dim; `3` mode bins) | Single-step mobile manipulator: 7-DoF arm + 3-DoF base (`x, y, yaw`) + mode (`arm / base / terminate`) | Closed-loop **3 Hz** (`280 ms` pacing, `<100 ms` budget); causal decode of `11` tokens; reuses TokenLearner tokens across windows (`1.7×` speedup) |
| **(2) Transformer + Diffusion Action Head** | **Octo** (2024)[^octo2024]<br>`27M` Small / `93M` Base + frozen `111M` `t5-base` | 1–2 RGB cams × `2` frames: 3rd-person `(2, 256, 256, 3)`, wrist `(2, 128, 128, 3)` + `16` T5 tokens / goal img | `(H, D)` continuous; default `(4, 7)` (e.g., `(64, 14)` ALOHA) | Continuous chunk: `4` steps × (6-DoF delta End-Effector (EEF) pose + gripper `0/+1`) | `1` Transformer pass → **20 DDPM** steps (cosine schedule) in 3-layer MLP (`hidden=256`); receding horizon (5–15 Hz); JAX |
| **(3) Diffusion Transformer (DiT)** | **RDT-1B** (2024)[^liu2024]<br>`1.2B` DiT + frozen SigLIP & T5-XXL | `3` RGB cams × `2` frames `(2, 3, 384, 384, 3)` + T5-XXL (`4096`-d) + proprio `z_t` (`128`-d + mask) + freq `c` + step `k` | `(64, 128)` continuous (masked to active robot dims, e.g., 14-D) | `64`-step continuous bimanual/single-arm trajectory in unified `128`-D physical space (joints, EEF, grippers, base) | **5 DPM-Solver++** steps through full `1.2B` DiT (alternating cross-attn to frozen SigLIP & T5-XXL); **6 chunks/s** (~381 actions/s) on **RTX 4090** |
| **(4) VLM + Discrete Action Token** | **OpenVLA** (2024)[^kim2024]<br>`7B` (SigLIP + DINOv2 + Llama 2 7B) | Single 3rd-person RGB `(224, 224, 3)` + Llama text prompt (no proprioception) | `(7,)` discrete IDs (`256` vocab bins → quantile unnorm) | Single-step 7-DoF single-arm delta EEF (`Δx, Δy, Δz, Δθ` + gripper) | **1 prefill + 7 autoregressive decode steps**; `bfloat16` (~15 GB VRAM); **~6 Hz** eager PyTorch on **RTX 4090** (remote server) |
| **(5) VLM + Diffusion Action Head** | **Diffusion-VLA** (2024)[^wen2024]<br>`Qwen2-VL` `2B/7B/72B` + Diffusion Policy head | `3` RGB cams (2 external + 1 wrist, shared SigLIP) + text prompt *(px res not in paper)* | Reasoning text tokens + continuous chunk `(H, D)` via per-robot MLP *(`H` not in paper)* | Self-generated subtask reasoning (injected via Feature-wise Linear Modulation (FiLM)) + joint-space trajectory | VLM generates reasoning + conditioning → Diffusion Policy head *(steps not in paper)*; `bfloat16` (8/4-bit degrades); **82 Hz (2B) / 42 Hz (7B)** on **A6000** w/ vLLM (`74 / 30 Hz` w/o) |
| **(6) VLM + Flow Matching Action Head** | **π₀** (2024)[^black2024]<br>`3.3B` (PaliGemma `3B` + `300M` MoE Action Expert) | `2–3` RGB cams (missing masked) + text prompt + proprio `q_t` `(18,)` (joint/gripper config, zero-padded) | `(50, 18)` continuous (`H=50`, zero-padded: 7–8-D arm, 14-D bimanual, 16–17-D mobile) | `50`-step continuous joint/base/gripper trajectory across single-arm, bimanual, and mobile robots | `1` VLM + `q_t` pass (**Key-Value (KV)-cached**) → **10 forward Euler** steps (`δ=0.1`) in `300M` expert; **73 ms** on-board (**86 ms** Wi-Fi) on **RTX 4090**; open-loop (re-infer every 16 @ 20 Hz / 25 @ 50 Hz) |
| **(7) VLM + Diffusion Transformer** | **GR00T N1** (2025)[^bjorck2025]<br>`2.2B` (Eagle-2 `1.34B` + DiT `~860M`) | `1+` RGB cams `(224, 224, 3)` (`64` pixel-shuffled tokens/frame) + text + per-embodiment proprio `q_t` | `(16, D_emb)` continuous (`H=16`, variable `D` via per-embodiment MLP) | `16`-step continuous motor actions (joints/rotations or EEF poses for whole-body Inverse Kinematics (IK)) | `1` Eagle-2 pass (**12th-layer** features, ~10 Hz) → **4 forward Euler** steps in cross-/self-attn DiT (up to 120 Hz); **63.9 ms** / chunk in `bfloat16` on **NVIDIA L40** |
| **(8) World Action Model (Video Diffusion)** | **Cosmos Policy** (2026)[^kim2026]<br>`2B` (`Cosmos-Predict2-2B` DiT + Wan2.1 VAE + T5-XXL) | `2–3` RGB cams → Wan2.1 spatiotemporal VAE (`16`-ch latents) + T5-XXL text + proprio `q_t` duplicated into latent frames (`11` total latent frames for 3 cams) | Denoised latent frames → `(H, D)` chunk (`(50, 14)` ALOHA, `(16, D)` LIBERO, `(32, D)` RoboCasa) + future obs latents + scalar value `V(s')` | Continuous joint/EEF action chunk (e.g., `50` steps = 2 s @ 25 Hz on ALOHA) + predicted future state & expected reward `V(s')` *(no VAE decode needed for actions/value)* | **5 EDM** denoising steps (**610 ms** on `1× H100`, LIBERO/RoboCasa) or **10 steps** (**950 ms** on `1× H100`, ALOHA; **160 ms** w/ 1-step ablation); executes full chunk open-loop; optional best-of-8 planning takes **4.9 s** on `8× H100` |

</div>

*(Notes: Kawaharazuka et al.[^kawaharazuka2025] place π₀ in category (6) as a flow-matching "action head," though architecturally π₀'s `300M` action expert shares self-attention across all 18 Transformer layers with the VLM backbone rather than sitting purely on top of its final layer. Row (8) extends Figure 4's seven sensorimotor categories to the 2026 **World Action Model (WAM)** paradigm—pretrained video-diffusion backbones that jointly denoise future observations and actions, matching Figure 5(3) of the survey.)*

### Convergence on output shape `(H, D)`

Looking across the table, the external output shape of VLA models is strongly converging on a
continuous **action chunk `(H, D)`** (`H` future timesteps × `D` action dimensions):

- **Single-step discrete binning (`(D,)`) is largely the older pattern.** Early models such as
  RT-1[^brohan2022] and base OpenVLA[^kim2024] quantize one control step into 256 uniform bins per
  dimension, which limits precision on dexterous tasks and caps control frequency (~3–6 Hz). Recent
  models—including π₀[^black2024], RDT-1B[^liu2024], GR00T N1[^bjorck2025], Diffusion-VLA[^wen2024],
  OpenVLA-OFT[^kim2025] (which replaces OpenVLA's autoregressive binning with parallel continuous
  chunk prediction), and 2026 WAMs such as Cosmos Policy[^kim2026]—all emit `(H, D)` continuous
  chunks.
- **Even modern discrete-token and hybrid VLAs still expose `(H, D)` externally:**
  - **FAST**[^pertsch2025] compresses an entire `(H, D)` trajectory along the temporal axis with a
    **Discrete Cosine Transform (DCT)** and **Byte Pair Encoding (BPE)** into discrete tokens, then
    detokenizes back into a continuous `(H, D)` chunk.
  - **π₀.₅**[^pi05_2025] trains jointly with discrete FAST tokens and a flow-matching action expert,
    and at inference time runs autoregressive decoding only for optional discrete subtask reasoning
    text while the flow-matching expert generates the continuous `(H, D)` chunk.
- **What still differs in `D` and auxiliary outputs:** While `(H, D)` is a clean common action
  contract, models handle cross-robot dimensionality `D` differently—zero-padding to a fixed max DoF
  (`18` in π₀), mapping into a shared physically interpretable vector (`128` in RDT-1B), swapping
  per-embodiment output MLPs (Octo, Diffusion-VLA, GR00T N1), or packing `(H, D)` into duplicated
  video latent frames (Cosmos Policy). In addition to the `(H, D)` chunk, some models emit optional
  auxiliary outputs: discrete subtask reasoning text (Diffusion-VLA, π₀.₅) or future observation
  latents and value estimates `V(s')` for test-time planning (WAMs like Cosmos Policy, discarded in
  direct-policy mode).

### Observations on input shape

Compared to outputs, inputs have converged on **modalities** but remain much more heterogeneous at
the **tensor** level:

- **Converged logical contract (3 modalities):** Most modern models (rows 3, 5, 6, 7, 8) take the
  same three inputs: **multi-view RGB cameras** (typically `2–3` views: 1–2 external/head + 1–2
  wrist, with missing views masked), a **natural-language instruction**, and **current
  proprioceptive state `q_t`** (joint angles / gripper / EEF pose; omitted only in earlier or
  simpler baselines such as RT-1 and base OpenVLA).
- **Heterogeneous tensor shapes & preprocessing:** Camera count, image resolution (`128 × 128` up
  to `384 × 384` or native aspect ratio), visual tokenizers (ViT patches, pixel-shuffle,
  TokenLearner, or 3D VAE latents), and `q_t` packing (zero-padding, unified physical vectors,
  per-embodiment MLPs, or latent-frame duplication) all differ by model.
- **Temporal history (`T_obs`) is *not* monotonically growing:** History actually *shrank* in many
  VLM-based policies—from `6` frames in RT-1 (2022) and `2` frames in Octo / RDT-1B (2024) down to
  **`1` current frame per camera** in OpenVLA, Diffusion-VLA, π₀, GR00T N1, and Cosmos Policy—to
  avoid multiplying visual token count (`cameras × history frames`) during VLM prefill and to avoid
  imitation-learning shortcuts from past state history. In 2026 WAMs, "video" primarily refers to a
  video-pretrained backbone that predicts *future* video latents: some models (such as
  DreamZero[^ye2026]) feed multi-frame visual history autoregressively via KV cache, whereas Cosmos
  Policy still takes only the current timestep's frames and repurposes the temporal axis to pack
  multiple camera views, `q_t`, actions, and future frames into one sequence.

### Observations on inference config

Inference configuration is less converged than output shape `(H, D)` and splits into **client-side
control parameters**, a **small universal request core**, **checkpoint-fixed metadata**, and
**model-specific extensions**:

- **Control-loop config lives on the robot client, not the model server:** Settings such as control
  frequency (Hz), execution horizon (`n_exec ≤ H`—e.g., executing `16` or `25` of `50` steps in π₀
  vs. all `50` on ALOHA or `16` of `32` on RoboCasa in Cosmos Policy), and temporal ensembling govern
  how the robot consumes chunks over time rather than a single inference call.
- **Small converged per-request core:** Across modern continuous-action VLAs and WAMs (rows 2, 3,
  5, 6, 7, 8), only a few per-request knobs generalize cleanly:
  - **`num_inference_steps` (`K`):** the number of denoising or Ordinary Differential Equation (ODE)
    integration steps (`1`–`20`), serving as the main latency-vs.-accuracy knob.
  - **`seed` (or explicit initial `noise`):** controls stochastic sampling and deterministic replay.
  - **Real-time serving controls:** candidate count (`num_candidates` / best-of-`N`, default `1`),
    staleness budget (`deadline_ms`, since an expired action is worse than a dropped request), and
    optional episode state (`session_id`, `reset`) for streaming/history policies (e.g., DreamZero).
- **Checkpoint-fixed parameters belong in server metadata:** Parameters such as `action_horizon`
  (`H`), `action_dim` (`D`), camera keys/resolutions, and solver schedules (DDPM cosine,
  DPM-Solver++, forward Euler, or Cosmos Policy's tuned EDM bounds `σ_min = 4, σ_max = 80`) are
  coupled to training. Treating them as **server-advertised metadata** rather than free-form request
  inputs avoids invalid shapes and fragile solver overrides.
- **Model-specific extensions need strict capability gating:** Several important knobs do not
  generalize across families and must fail loudly if unsupported rather than being silently ignored
  (where silent fallback can cause unsafe robot motion):
  - **Real-Time Chunking (RTC) guidance:** conditions asynchronous denoising on the previous chunk's
    unexecuted tail and `inference_delay`; schemas are still diverging across implementations.
  - **Classifier-Free Guidance (CFG):** exposed by some video-diffusion WAMs (sometimes with separate
    video and action scales) and unused by flow-matching VLAs such as π₀ and GR00T N1.
  - **Auxiliary modes & outputs:** discrete subtask reasoning controls (Diffusion-VLA, π₀.₅) and
    WAM-specific options (returning future observation latents / `V(s')` for planning, or switching
    action modes).

## Shared serving infrastructure across models

Even though the eight architecture families above differ in backbone, tokenizer, and action head,
production robotics serving repeatedly hits the same systems problems. Building these pieces once
inside an inference engine keeps teams from rebuilding the same infrastructure for every new policy.

### 1. Cross-stage KV handoff and dual-rate control (S0 / S1 / S2)

Modern policies increasingly split slow, heavy reasoning from fast motor control across timescales,
processes, or GPUs:

```mermaid
flowchart LR
    subgraph Robot["Robot (Local Embedded)"]
        S0["System 0 (S0)<br/>50–1000 Hz (1–20 ms)<br/>Motor / PID loop + ChunkBuffer"]
    end

    subgraph Server["Policy Inference Engine (GPU Server)"]
        direction TB
        S2["System 2 (S2)<br/>0.5–5 s<br/>Slow VLM / reasoning backbone"]
        S1["System 1 (S1)<br/>10–100 ms / chunk<br/>Fast diffusion / flow policy"]
        S2 -- "cross-stage KV / latent handoff" --> S1
    end

    S0 -- "obs + state + deadline_ms<br/>+ RTC tail (MsgPack)" --> S1
    S1 -- "action chunk (H, D)" --> S0
```

- **System 0 / System 1 / System 2 (S0/S1/S2) tiers:** **System 0 (S0)** is the hard-real-time local
  motor or Proportional-Integral-Derivative (PID) loop (50–1000 Hz) that stays on the robot—never on
  a remote GPU server. **System 1 (S1)** is the fast visuomotor policy (10–100 ms per chunk)
  emitting `(H, D)` motor trajectories. **System 2 (S2)** is a heavier VLM or reasoning model
  (0.5–5 s) that interprets instructions or scene changes and conditions S1.
- **Why cross-stage KV handoff does not scale per model:** In shared-attention VLAs (such as
  π₀[^black2024], π₀.₅[^pi05_2025], and Alpamayo 2[^alpamayo2]), Stage 0 (the VLM) computes
  per-layer Key-Value (KV) caches over images, text, and optional reasoning tokens, and Stage 1 (the
  action expert) attends to those cached `K/V` tensors across every denoising step instead of
  re-running the VLM. When Stage 0 and Stage 1 are split into separate serving stages—so Stage 0 can
  use an autoregressive LLM engine's PagedAttention and continuous batching while Stage 1
  micro-batches diffusion denoising—passing `K/V` is no longer a local tensor pointer. It requires
  **GPU-to-GPU zero-copy transport** (CUDA IPC / NVLink / RDMA, e.g., via NIXL/UCX), **extracting
  paged KV blocks into contiguous per-layer buffers**, and **lease/lifetime management** so Stage 0
  does not evict KV while Stage 1 is still denoising. For example, vLLM-Omni already runs
  synchronous 1:1 two-stage KV handoff for Alpamayo 2 Super[^alpamayo2_vllm] (`Qwen3-VL` →
  `NixlConnector` → right-padded batched trajectory expert), while fully asynchronous dual-rate
  S2+S1 (an overwrite-oldest `latest_s2_latent` slot so S1 never waits on S2) remains an active
  roadmap goal[^sglang53203].

<img src="./assets/pi05-attention-mask.png" alt="π₀.₅ unidirectional block attention mask" width="480" />

*Figure 18 from the π₀.₅ paper[^pi05_2025]: why cross-stage KV handoff is possible. The VLM prefix (`Image`, `Prompt`, `State`) never attends to `Action Expert Embeddings` (pale top-right block), so Stage 0 can run independently and hand off its per-layer Keys/Values once while Stage 1's action expert reads them across every denoising step (dark bottom-left block).*

### 2. Real-time scheduling, deadlines, and chunk handoff (EDF & RTC)

- **Earliest-Deadline-First (EDF) scheduling & staleness expiry:** Standard First-In-First-Out
  (FIFO) queues are dangerous when multiple robots share a GPU. With EDF, each request carries a
  relative latency budget (`deadline_ms`): the scheduler runs whichever robot's control deadline
  expires soonest and **drops already-expired requests before launching GPU work**, because acting
  on a stale observation is worse than dropping the request and letting S0 hold/fallback.
- **Real-Time Chunking (RTC)[^black2025rtc]:** Without RTC, an action-chunking policy either pauses
  the robot between chunks or overlaps execution asynchronously—risking jerky jumps when a
  multimodal policy switches modes mid-trajectory, especially under variable network and batching
  jitter. RTC solves this by executing the unexecuted tail of the previous chunk (`inference_delay`
  steps) while conditioning the next chunk's denoising on those in-flight actions. It belongs in the
  shared engine layer for three reasons:
  1. **Model-agnostic client & wire bookkeeping:** tracking remaining rows in a `ChunkBuffer`,
     measuring `inference_delay`, sending `{previous_actions, inference_delay}`, and splicing
     replies works identically across any `(H, D)` policy.
  2. **Reusable flow-matching guidance:** inference-time RTC wraps any flow-matching or diffusion
     velocity step without retraining (shared across policies such as π₀[^black2024],
     π₀.₅[^pi05_2025], GR00T N1[^bjorck2025], and LingBot-VLA-2.0[^lingbotvla2]).
  3. **Systems integration with batching, CUDA graphs, and EDF:** making guided denoising (or
     vector-Jacobian product guidance, which breaks `torch.inference_mode()`) coexist with dynamic
     batching, CUDA graph capture, and EDF scheduling is an engine problem rather than a model
     architecture problem.
  *(Caveat: RTC does not apply to discrete autoregressive heads such as RT-1 or base OpenVLA, and
  policies that train directly with prefix-action inputs—such as Motubrain 2.0—or pack actions into
  video latent frames—such as Cosmos Policy—still need a thin model-specific adapter.)*

### 3. Heterogeneous continuous batching (ragged-prefix denoising & step segmentation)

Robots in a fleet arrive asynchronously with different prompt lengths, active camera masks, and
requested denoising step counts `K`. Two engine techniques provide the flow-matching analogue of
LLM continuous batching during the action-denoising stage:

- **Ragged-prefix action denoising:** After VLM prefix prefill (which still pads/buckets prompts),
  compacts each request's valid prefix Key/Value tokens—stripping prompt padding and masked-out
  cameras—to the front of a fixed-stride slot (`[batch * stride, kv_heads, head_dim]`). Each
  denoising step writes the action K/V tokens right after each request's valid prefix and runs
  variable-length FlashAttention (`varlen_attn` with per-row `seqused_k`), so **one CUDA graph per
  batch size** serves any mix of prefix lengths without computing over padding.
- **Step-segmented scheduling:** Dispatches each batch up to its nearest completion boundary
  (`min(remaining)` steps across the batch), keeping each request's own timestep grid and step size
  `dt = -1 / K`. A request asking for `K = 4` finishes and returns at step 4 while a `K = 10`
  request re-queues its compacted flow state (preserving its original arrival time and EDF
  deadline) to batch with new arrivals—preventing low-`K` requests from stalling behind high-`K`
  ones without breaking CUDA-graphed segments.

### 4. Episode session state, paged KV, and prefix caching

- **Stateful episode sessions (commit-after-success):** Streaming and world-action policies that
  retain visual, action, or KV history across control ticks (e.g., DreamZero, Praxis) need an
  engine-level session manager with Least Recently Used (LRU) eviction, GPU byte budgets, and
  **commit-after-success** semantics so a failed or expired call does not corrupt robot history.
- **Paged KV reuse & conditioning caches:**
  - *Causal WAMs* can reuse an LLM engine's paged `KVCacheManager` directly (as vLLM-Omni's
    `ARDiffusionEngine` does for DreamZero).
  - *Decoupled text encoders* (which encode the task instruction independently of camera frames,
    such as the `~4.7B` T5-XXL encoder in RDT-1B and Cosmos Policy) can cache text embeddings
    across hundreds of consecutive control ticks of the same instruction even as images change
    every tick.
  - *Joint VLM prefixes with bidirectional attention* (such as π₀ and π₀.₅) **cannot** reuse a
    partial text-only KV prefix when camera frames change, because every prefix token attends
    bidirectionally to the image tokens; prefix caching there is limited to **exact-match
    `(image, prompt)` reuse** (e.g., static frames, retries, or deterministic eval replays) plus
    intra-request reuse across the `K` denoising steps.

### 5. Binary control transport & primitives inherited from LLM/diffusion engines

- **Robotics-specific wire protocol & discovery:** Unlike text LLMs (JSON + base64 over HTTP/SSE),
  a 10–50 Hz robot control loop exchanges multi-camera RGB frames, float proprioception vectors,
  and dense `(H, D)` float chunks on every tick. Binary MessagePack + NumPy codecs over persistent
  WebSockets, media decode budgets, and machine-readable handshake metadata (`image_keys`,
  `state_dim`, `H`, `D`, capabilities) cut serialization overhead and let clients fail fast on
  sensor/joint mismatches before moving a physical robot.
- **Execution & RL primitives inherited from LLM/diffusion engines:** CUDA graphs (with
  prompt-length bucketing), FP8 / INT8 / NVFP4 quantization, Tensor / Sequence / CFG parallelism,
  diffusion step caching, auth/observability, and live weight updates (plus LoRA swaps) for online
  Reinforcement Learning (RL) rollouts are *not* unique to robotics—they already exist in modern
  LLM and multimodal-diffusion engines. Inheriting them is precisely why teams extend an existing
  multimodal engine (SGLang or vLLM-Omni) rather than building a standalone robotics engine from
  scratch.

### Summary: engine responsibility vs. model-specific logic

| Layer | Reusable Across Models (Engine Responsibility) | Stays Model-Specific (Policy / Processor Responsibility) |
| --- | --- | --- |
| **Transport & contract** | Binary MessagePack + NumPy codecs, persistent WebSockets / HTTP, media decode budgets, handshake metadata, auth & observability | Dataset/embodiment normalization, camera key layouts, coordinate frames and joint units |
| **Scheduling & batching** | EDF deadline scheduling, pre-launch staleness dropping, ragged-prefix denoising, step-segmented continuous batching | Action horizon `H`, action dim `D`, solver schedules (`σ_min`, Euler / DDPM / DPM-Solver++) |
| **Memory & state** | Cross-stage KV transfer, episode session managers (LRU + VRAM caps), decoupled text-embedding caching & exact-match prefix KV caching, paged KV cache for causal WAMs & autoregressive VLM stages | Model-specific conditioning structure (e.g., latent frame injection vs. cross-attention vs. FiLM) |
| **Execution & training loop** *(shared with LLM / diffusion engines)* | CUDA graphs with prompt-length bucketing, FP8 / INT8 / NVFP4 quantization, diffusion step caching, Tensor / Sequence / CFG parallelism, live RL weight sync | Custom model architectures, per-embodiment input/output MLPs, and RTC/guidance math details |

## Do we need a dedicated robotics inference engine?

In Large Language Model (LLM) serving, nearly every model runs the same decoder-only autoregressive
loop, making a universal engine an obvious win even for a single deployment. In robotics, the answer
is **yes—but with a narrower boundary and a different primary driver**:

- **When a model-specific runtime is still enough (`batch = 1` edge):** A single standalone robot
  running one pinned 2–3B policy locally on an onboard GPU or System-on-Chip (SoC) (e.g., an RTX
  4090 or Jetson) gains nothing from continuous multi-robot batching or EDF queuing. A tight
  compiled edge runtime (TensorRT, `torch.compile`, or JAX JIT) avoids Python framework overhead
  and garbage-collection jitter, while still reusing single-robot primitives such as local RTC,
  prefix/KV caching, and onboard S2/S1 decoupling.
- **When a shared robotics inference engine pays off:**
  1. **Decoupling robot software from model churn:** Swapping policies (π₀.₅ → GR00T N1 → DreamZero
     → Cosmos Policy) behind one binary serving contract and client SDK without rewriting control
     stack plumbing.
  2. **Multi-stage & multi-GPU policies:** Orchestrating S2 + S1 KV handoff or serving large 2B–14B
     WAMs across GPUs without re-implementing distributed runtimes per model.
  3. **High-throughput workloads (fleets, simulation, and online RL):** Serving a multi-robot
     workcell, running parallel simulator evaluations (LIBERO, RoboCasa, ManiSkill), or driving
     online RL post-training rollouts with live weight sync.

### Why multi-robot serving tips the balance (wins and limits)

Serving `N` robots (or parallel sim environments) concurrently on one GPU makes the shared-engine
case sharpest—with three robotics-specific caveats:

- **Memory-bandwidth amortization (the big win):** At `batch = 1`, lightweight action experts
  (π₀'s `300M` expert over `50` tokens; GR00T N1's `860M` DiT over `16` tokens) and autoregressive
  decode steps are **High Bandwidth Memory (HBM)-bandwidth-bound**—streaming weights from memory for
  only a handful of tokens. Batching `N` robots reads the weights once per step, scaling throughput
  nearly linearly up to the GPU's compute roofline with minimal per-robot latency penalty, while
  sharing one resident weight copy and cached task prefixes across the fleet.
- **Limit 1 — Compute-bound stages do not batch for free:** Multi-camera vision encoders (`2–3`
  views per robot) and full video-diffusion backbones (e.g., Cosmos Policy's `11` latent frames)
  saturate compute *already at `batch = 1`*, so batching `N` robots scales per-robot latency nearly
  linearly unless stages are disaggregated across GPUs.
- **Limit 2 — Tiny batch-formation window:** Waiting 20–50 ms to pack a batch is acceptable for LLM
  chat, but eats a major fraction of a 50–100 ms robot control budget. Multi-robot engines therefore
  rely on **opportunistic (near-zero-wait) batching** paired with client-side RTC to absorb jitter.
- **Limit 3 — Autonomy and network-tethering trade-off:** Multi-robot batching assumes robots can
  stream observations to a shared server, which breaks standalone autonomy (adding network latency
  jitter, dropout risk, and a central single point of failure). Because of this, centralized
  serving is rarely a public cloud for fast S1 motor loops; instead, it appears in three concrete
  topologies:
  - **On-prem Local Area Network (LAN) workcells:** One local GPU server (0.5–2 ms round-trip)
    driving fixed factory, warehouse, kitchen, or lab arms where wired/private-wireless
    connectivity is controlled.
  - **Simulation & online RL clusters:** Driving hundreds of parallel simulator rollouts (Isaac
    Lab, LIBERO, RoboCasa, ManiSkill) for evaluation and post-training—the largest consumer of
    datacenter policy serving even when the final shipped robot runs 100% offline onboard.
  - **Hybrid onboard-S1 / offboard-S2:** For untethered mobile, home, or field robots, keeping
    **S0 + S1 completely onboard** so the robot operates safely offline, and offloading only an
    optional heavy **S2** reasoning model to a local or cloud server with graceful degradation if
    the connection drops.

### How open-source engines approach this today *(as of December 28, 2026)*

Both major open-source serving projects are extending their **multimodal/diffusion** runtimes rather
than building robotics-only engines from scratch, converging on MessagePack + NumPy WebSockets,
handshake metadata, managed episode sessions, and RL rollout integration:

- **SGLang** (`sglang.multimodal_gen`)[^sglang53203]: Emphasizes a unified `/v1/actions/*` +
  `/openpi/policy` API over a shared 4-stage VLA pipeline (`ObservationPreprocess → PrefixEncoding
  → ActionDenoising → ActionPostprocess`) with ragged CUDA-graphed denoising, EDF step-segmented
  scheduling (`deadline_ms`), engine-level inference-time RTC guidance, commit-after-success
  `RealtimeSessionCache`, and live weight updates for RL. Abstractions are still maturing (EDF and
  engine-level RTC currently target Pi0.5 and cannot yet be combined; WAMs such as Cosmos3 and
  Motubrain 2.0 still use custom adapters).
- **vLLM-Omni**[^vllmomni1987][^vllmomni6069]: Emphasizes **composable multi-stage pipelines** and
  **direct reuse of vLLM's LLM internals**—running a reasoning VLM stage and transferring
  per-request KV prefixes via `NixlConnector` to a batched trajectory diffusion stage (Alpamayo 2),
  driving vLLM's paged `KVCacheManager` inside an `ARDiffusionEngine` for causal world models
  (DreamZero), managing world-model sessions via an opt-in `SessionStateManager`, and keeping the
  `WS /v1/realtime/robot/openpi` serving boundary thin while leaving dataset/embodiment transforms
  inside each model pipeline.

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

[^sglang53203]: SGLang Physical AI / Robotics Roadmap. [sgl-project/sglang#53203](https://github.com/sgl-project/sglang/issues/53203).

[^vllmomni1987]: vLLM-Omni RFC: World Model Support. [vllm-project/vllm-omni#1987](https://github.com/vllm-project/vllm-omni/issues/1987).

[^vllmomni6069]: vLLM-Omni RFC: Robot Policy Serving Contract for VLA Models. [vllm-project/vllm-omni#6069](https://github.com/vllm-project/vllm-omni/issues/6069).

[^alpamayo2]: NVIDIA. *Alpamayo 2* (model card: [nvidia/Alpamayo2-Super](https://huggingface.co/nvidia/Alpamayo2-Super); reference repo: [NVlabs/alpamayo2](https://github.com/NVlabs/alpamayo2)).

[^alpamayo2_vllm]: vLLM-Omni Alpamayo 2 Super two-stage deployment config ([`alpamayo2_super.yaml`](https://github.com/vllm-project/vllm-omni/blob/13e5d6a9b59f33d6d924bc5d097d5c7c5b515e59/vllm_omni/deploy/alpamayo2_super.yaml)) and recipe ([`Alpamayo2-Super-H200.md`](https://github.com/vllm-project/vllm-omni/blob/13e5d6a9b59f33d6d924bc5d097d5c7c5b515e59/recipes/NVIDIA/Alpamayo2-Super-H200.md)).

[^black2025rtc]: Black, K., Galliker, M. Y., & Levine, S. (2025). *Real-Time Execution of Action Chunking Flow Policies*. [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).

[^lingbotvla2]: Robbyant. *LingBot-VLA-2.0* (repo: [Robbyant/lingbot-vla-v2](https://github.com/Robbyant/lingbot-vla-v2); model card: [robbyant/lingbot-vla-v2-6b](https://huggingface.co/robbyant/lingbot-vla-v2-6b)).
