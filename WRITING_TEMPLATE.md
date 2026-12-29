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

One or two paragraphs: the question, why it matters, what the reader will know at the end.

## TL;DR

3–5 bullets.

## 1 The question

## 2 What the code does (with paths)

## 3 What's missing, and what is being done about it

## References
```

## Rules

- **Write for a broad audience.** Assume readers know Python and basic ML, but not robotics or
  SGLang internals. Expand acronyms and define jargon (PID, VLA, action chunk, flow matching, RTC)
  the first time they appear, and don't rely on the author's own background.
- **Follow *The Elements of Style*.** Omit needless words. Keep sentences short—one idea per
  sentence, no long chained clauses or stacked modifiers. Prefer the active voice, definite
  statements, concrete terms, and parallel structure.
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
- **Link sources instead of quoting them.** Cite issues, PRs, papers and docs by link using footnote
  syntax (`[^1]` / `[^palme]`, enabled via `markdown-it-footnote`); keep quotes short and rare.
- **Diagrams in Mermaid** (` ```mermaid ` blocks render on the site).
- **Public material only**: nothing from internal chats, unreleased work or private repos.
