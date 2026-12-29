---
title: Do we need an inference engine for robotics?
date: 2026-12-29
tags: [vla, wam, sglang, vllm-omni, serving]
status: draft
---

# Do we need an inference engine for robotics?

Recently, I came across the SGLang robotics project. Soon after, I noticed vLLM-Omni aiming at the
same goal: a shared inference engine for modern robot policies. Their target includes
Vision-Language-Action (VLA) models, which map camera images and text directly to motor commands. It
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

## 1 Eight representative VLA and WAM architectures

## 2 Shared serving problems across models

## 3 When a robotics inference engine pays off—and its limits

## 4 How SGLang and vLLM-Omni approach this today

## References
