# Notes: Vision, LLMs, and Robotics

Working notes to collect ideas before compiling them into a post.

## What is VLA?

According to Kawaharazuka et al. [^kawaharazuka2025], a **Vision-Language-Action
(VLA)** model takes visual observations and natural-language instructions as required inputs (with
optional additional sensory modalities) and directly generates robot control commands. Models where
a high-level Vision-Language Model (VLM) only selects from a fixed set of pre-trained skills or
control primitives are excluded from this definition.

### What is not considered VLA?

A classic example of a decoupled (non-VLA) system is **SayCan** (*Do As I Can, Not As I
Say*)[^ahn2022]. Instead of generating motor commands end-to-end, SayCan pairs a frozen, prompted
Large Language Model (LLM) ("Say") with a fixed library of pre-trained low-level skills and their
learned value functions ("Can"). At each step, the LLM scores each candidate skill description by
how likely it is to advance the high-level instruction (task-grounding), while a
reinforcement-learning value function estimates each skill's probability of succeeding from the
current visual state (world-grounding). SayCan multiplies the two scores, selects the
highest-scoring skill, and delegates execution to that skill's separate low-level policy—making the
LLM a high-level skill selector rather than a direct robot controller.

- Decoupled planners such as SayCan[^ahn2022] can directly benefit from an LLM inference engine:
  their high-level planner is a standard frozen LLM (scoring many candidate skills against a shared
  prompt and history prefix at each step).

## VLA models

![Timeline of major Vision-Language-Action (VLA) models](./assets/VLA-models.png)

*Figure 2 from Kawaharazuka et al.[^kawaharazuka2025]: historical progression of representative VLA models.*

Kawaharazuka et al.[^kawaharazuka2025] already cover model architectures and design trade-offs. For
a side-by-side comparison of the seven sensorimotor VLA architectures (plus 2026 World Action
Models), see [Representative VLA Architectures](./vla-architectures). Below are individual notes on
selected models focused on their **inputs**, **inference pipeline**, and **outputs**.

### OpenVLA

![OpenVLA model architecture](./assets/open-vla.png)

*OpenVLA architecture from Kim et al.[^kim2024]: fused DINOv2 + SigLIP vision encoder, MLP projector, Llama 2 7B backbone, and action de-tokenizer.*

OpenVLA[^kim2024] is a 7B-parameter autoregressive VLA fine-tuned from the Prismatic-7B VLM on
single-arm manipulation data from Open X-Embodiment.

- **Inputs:**
  - One third-person RGB camera image resized to `224 × 224` px (no multi-view wrist cameras or
    proprioceptive robot state in the base model).
  - A natural-language instruction formatted as a text prompt (e.g.,
    `"What should the robot do to {task}? A:"`), tokenized with the Llama tokenizer.
- **Pipeline:**
  1. **Dual vision encoder (~600M params):** Pre-trained **SigLIP** and **DINOv2** encode image
     patches separately and concatenate their feature vectors channel-wise.
  2. **Projector:** A 2-layer Multi-Layer Perceptron (MLP) maps concatenated visual patch features
     into the LLM's token embedding space ("patch-as-token").
  3. **LLM backbone:** **Llama 2 7B** runs standard autoregressive next-token prediction. The 256
     least-used tokens in the Llama vocabulary are overwritten to represent 256 uniform action bins
     spanning the 1st–99th percentile of each training action dimension.
  4. **Action de-tokenizer:** Maps the 7 predicted discrete token IDs back to continuous values
     using dataset-specific quantile unnormalization statistics.
- **Outputs:**
  - A single-step **7-DoF** (7 Degrees of Freedom) continuous action for single-arm end-effector
    control: translation delta (`Δx, Δy, Δz`), rotation delta (`Δθ`), and gripper command (no action
    chunking—each forward pass decodes 7 tokens for 1 control step).
- **Serving:**
  - Executes as a standard VLM pass (**1 prefill + 7 autoregressive decode steps**), so it maps
    directly onto a conventional LLM/VLM serving engine.
  - Paper baseline (eager PyTorch, no compilation/speculative decoding): ~15 GB GPU memory in
    `bfloat16`, running at ~6 Hz on an NVIDIA RTX 4090, with a remote inference server streaming
    actions to the robot.

### Octo

![Octo model architecture](./assets/octo.png)

*Figure 2 from Octo Model Team et al.[^octo2024]: task/observation tokenizers, block-wise causal Transformer with readout tokens, and modular diffusion action head.*

Octo[^octo2024] is the first VLA to leverage Diffusion Policy, trained on 800k trajectories from Open
X-Embodiment in two lightweight variants: **Octo-Small (27M)** and **Octo-Base (93M)** (plus a
frozen 111M `t5-base` language encoder).

- **Inputs:**
  - Multiple RGB camera inputs with **2 frames of history** (two consecutive policy timesteps—frame
    rate is not a model input and varies by dataset/robot, e.g., 5–15 Hz across Appendix F
    evaluations): third-person camera (`256 × 256` px) and optional wrist camera (`128 × 128` px);
    missing cameras are masked out. (New modalities such as proprioception or force-torque can be
    added via fine-tuning.)
  - Task specification via a natural-language instruction and/or a goal image.
- **Pipeline:**
  1. **Modality-specific tokenizers:** A frozen pre-trained **`t5-base` (111M)** encoder produces 16
     language tokens; a shallow Convolutional Neural Network (CNN) with `16 × 16` patching produces
     256 tokens per third-person frame and 64 tokens per wrist frame.
  2. **Block-wise causal Transformer backbone (27M / 93M):** Processes task tokens, observation
     tokens, and learned **readout tokens** in a **single forward pass** per prediction. Readout
     tokens passively attend to past task/observation tokens (similar to BERT `[CLS]`) to form a
     compact conditioning embedding.
  3. **Diffusion action head:** A small **3-layer residual MLP (hidden size 256)** runs **20 DDPM
     (Denoising Diffusion Probabilistic Model) denoising steps** with a cosine noise schedule,
     conditioned on the readout embedding—without re-running the Transformer backbone on each step.
- **Outputs:**
  - A continuous **action chunk** tensor of shape `(batch_size, action_horizon, action_dim)` —
    default pre-trained checkpoints predict `(1, 4, 7)` (4 future steps × 6-DoF delta end-effector
    pose + absolute gripper `0` closed / `+1` open), executed with receding-horizon control. Action
    heads can be swapped during fine-tuning for other shapes and spaces (e.g., `(batch_size, 64, 14)`
    for ALOHA bimanual joint control).
- **Serving:**
  - **No autoregressive token decode and no LLM backbone:** Runs `1 Transformer forward pass → 20
    lightweight MLP denoising steps` (originally released in JAX). Because the backbone is <100M
    parameters, Octo does not require an LLM serving engine, but it established the **single
    backbone pass + multi-step continuous action-head denoising** pattern later scaled up to
    billion-parameter VLM backbones.

#### How denoising outputs an action horizon

Diffusion does not generate actions step-by-step left-to-right. Instead, Octo flattens the entire
future action chunk (`action_horizon × action_dim`, e.g., `4 × 7 = 28` floats) into one noisy vector
and denoises all steps **in parallel**:

```python
# 0. Run the Transformer backbone ONCE for the current observations and task
e = transformer(images, task_prompt)        # fixed readout embedding (e.g., 768-d)

# 1. Start from pure Gaussian noise of the flattened output shape (4 * 7 = 28)
x = randn(28)

# 2. Iteratively denoise 20 times with the 3-layer MLP head (sigma[1] = 0 on the last step)
for k in [20, 19, ..., 1]:
    pred_noise = mlp_head(x, e, k)
    x = alpha[k] * (x - gamma[k] * pred_noise) + sigma[k] * randn(28)

# 3. Reshape into the action horizon (and unnormalize)
actions = x.reshape(4, 7)
```

Unlike an MSE regression head—which averages multimodal demonstrations (e.g., going left vs. right
around an obstacle) into an invalid middle path—starting from random noise lets diffusion converge
to one coherent multi-step trajectory.

#### One training step (how gradients reach the Transformer)

Training does **not** unroll the 20-step inference loop. Each step samples a single random noise
level `k` and backpropagates the noise-prediction MSE loss end-to-end through the readout embedding
`e` (`loss → mlp_head → e → Octo Transformer → CNN image encoder`, stopping at the frozen `t5-base`
language encoder; see
[`DiffusionActionHead.loss`](https://github.com/octo-models/octo/blob/241fb3514b7c40957a86d869fecb7c7fc353f540/octo/model/components/action_heads.py#L466-L526)):

```python
# 1. Forward through encoders and Transformer (t5-base frozen; CNN + Transformer trainable)
lang_tokens = stop_grad(t5_base(instruction))
img_tokens  = cnn_tokenizer(images)
e           = transformer(lang_tokens, img_tokens, readout_tokens)  # differentiable

# 2. Corrupt the flattened ground-truth action chunk at ONE random noise level k
k     = randint(0, 20)
eps   = randn(28)
x_k   = sqrt(alpha_bar[k]) * true_action_chunk_flat + sqrt(1 - alpha_bar[k]) * eps

# 3. Single forward pass of the diffusion MLP head and MSE loss on predicted noise
pred_eps = mlp_head(x_k, e, k)
loss     = mse(pred_eps, eps)

# 4. Jointly update MLP head, Transformer, readout tokens, and CNN via AdamW
loss.backward()
```

*(In Octo's actual JAX implementation, `actions` are clipped to `[-5.0, 5.0]` and the loss is
evaluated across all timesteps in `window_size`, masked by `timestep_pad_mask & action_pad_mask`.)*

### π₀

![π₀ model architecture](./assets/pi0.png)

*Figure 3 from Black et al.[^black2024]: pre-trained PaliGemma VLM backbone (`SigLIP 400M + Gemma 2.6B`) paired with a `300M` flow-matching action expert.*

## References

[^kawaharazuka2025]: Kawaharazuka, K., Oh, J., Yamada, J., Posner, I., & Zhu, Y. (2025). *Vision-Language-Action Models for Robotics: A Review Towards Real-World Applications*. [arXiv:2510.07077v1](https://arxiv.org/abs/2510.07077v1).

[^ahn2022]: Ahn, M., Brohan, A., Brown, N., et al. (2022). *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances*. [arXiv:2204.01691](https://arxiv.org/abs/2204.01691).

[^kim2024]: Kim, M. J., Pertsch, K., Karamcheti, S., et al. (2024). *OpenVLA: An Open-Source Vision-Language-Action Model*. [arXiv:2406.09246](https://arxiv.org/abs/2406.09246).

[^octo2024]: Octo Model Team, Ghosh, D., Walke, H., et al. (2024). *Octo: An Open-Source Generalist Robot Policy*. [arXiv:2405.12213](https://arxiv.org/abs/2405.12213).

[^black2024]: Black, K., Brown, N., Driess, D., et al. (2024). *π₀: A Vision-Language-Action Flow Model for General Robot Control*. [arXiv:2410.24164](https://arxiv.org/abs/2410.24164).
