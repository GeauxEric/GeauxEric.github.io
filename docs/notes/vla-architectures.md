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
