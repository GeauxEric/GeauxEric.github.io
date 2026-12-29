# Writing template

## File and front matter

Posts live in `docs/posts/`, named `YYYY-MM-DD-short-slug.md`. Start each with:

```markdown
---
title: Serving a robot policy is not serving an LLM
date: 2027-01-05
tags: [vla, sglang, serving]
status: draft            # draft | published
---
```

When a post is published, set `status: published` and add it to `docs/posts/index.md`.

## Structure

```markdown
# Title

Personal blog opening (not a paper abstract): what sparked the inquiry, why it stood out, and what
I dug into.

Concise findings bullets (3–5 short bullets, doubling as the TL;DR).

A brief, plain signpost of the sections that follow.

## 1 ...

## 2 ...

## References
```

## Rules

- **Write for a broad audience.** Assume readers know Python and basic ML, but not robotics or
  SGLang internals. Expand acronyms and define jargon (PID, VLA, action chunk, flow matching, RTC)
  the first time they appear, and avoid introducing one-off acronyms you never reuse.
- **Follow *The Elements of Style*.** Omit needless words. Keep sentences short—one idea per
  sentence, no long chained clauses or stacked modifiers. Prefer the active voice, definite
  statements, concrete terms, and parallel structure—including conceptual parallelism (pair terms at
  the same abstraction level, such as *denoising or flow-matching* rather than *denoising or ODE*).
- **Be literal and skip incidental noise.** Avoid loose metaphors or compressed shorthand (`flat`,
  `model churn`, `solo onboard robots`). Drop minor details (such as parameter defaults) that do not
  advance the argument.
- **No real code—pseudocode is fine.** Explain ideas in prose, diagrams, and short pseudocode
  rather than pasting implementation code. Each section should make sense without opening external
  links; code links are evidence, not the explanation.
- **Pin code links to a commit**, never to `main`, for example
  `https://github.com/sgl-project/sglang/blob/<sha>/python/sglang/...#L229`. Paths in SGLang move.
- **Separate measured from read.** Mark which claims come from running something and which come
  from reading code. Every number names its hardware, model, checkpoint revision and settings.
- **Point to surveys instead of re-summarizing background.** Don't write our own mini-histories or
  literature reviews of well-covered topics; cite an authoritative review paper or textbook and
  keep only the context the post's argument needs.
- **Fact-check every model claim and cite primary sources.** Verify architectural details and
  serving flags against the original papers, docs, or commit-pinned code—never hand-wave with
  "some models" when specific models and footnotes can back the claim.
- **Link sources instead of quoting them.** Cite issues, PRs, papers and docs by link using footnote
  syntax (`[^1]` / `[^palme]`, enabled via `markdown-it-footnote`); keep quotes short and rare.
- **Number figures and tables sequentially per post.** Start at `Figure 1.` and `Table 1.` and
  increment in order of appearance. When reusing a figure from a paper, cite the original number
  inside the caption instead of adopting it—for example, `Figure 1. ... (source: Figure 4 of
  Kawaharazuka et al.[^kawaharazuka2025]).`
- **Diagrams in Mermaid** (` ```mermaid ` blocks render on the site).
- **Public material only**: nothing from internal chats, unreleased work or private repos.
