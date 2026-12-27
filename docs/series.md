# Series plan

A working outline. Each post starts from a question that came up while building
`sglang-robotics-client` or reading the robotics roadmap
([sgl-project/sglang#53203](https://github.com/sgl-project/sglang/issues/53203)). Order and titles
will change.

| # | Working title | Question it answers | Source material |
|---|---|---|---|
| 1 | Why serving robot policies is a hard problem (**draft**) | What is the scope of the problem, and why is it harder than serving an LLM? | Action API survey; failures found in the client work |
| 2 | What `/v1/actions/metadata` tells you, and what it doesn't | Shapes vs meaning: joint slices, frames, units, control rate, bounds, `policy_version` | Metadata deep dive |
| 3 | The 32 columns nobody labels | Pi0.5 padding, cross-embodiment checkpoints, and where joint names and fps actually live | Pi0.5 config and Hub files traced end to end |
| 4 | Normalized in, normalized out | The server never applies LeRobot normalization: what breaks when you send raw state | `pi05_preprocess` state binning, postprocess path |
| 5 | Real-time chunking, three ways | Pi0.5 soft guidance, Motubrain2 hard prefix, server sessions, and one protocol for all | RTC survey across families |
| 6 | Prefill and decode for robot policies | Do VLA pipelines have common stages, and does an LLM-style split make sense? | Pipeline stage survey |
| 7 | Building a zero-dependency robot client | HTTP/WS client, `ChunkBuffer`, and a fixed-rate control loop | sglang-robotics-client milestones |
| 8 | Where the 45 ms went | Stage latencies, queue wait and spikes on an H100 Pi0.5 server | Control-loop measurements |

Ideas for later: ROS 2 bridge; multi-robot fleet scheduling; `policy_version` and hot weight swaps;
driving policies on the same API.
