# Writing template

## File and front matter

Posts live in `docs/posts/`, named `YYYY-MM-DD-short-slug.md`. Start each with:

```markdown
---
title: Serving a robot policy is not serving an LLM
date: 2027-01-05
tags: [ai, systems, serving]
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

## Section heading (unnumbered)

## Next section heading

## References
```

## Rules

- **Write for a broad audience.** Assume readers know Python and basic ML, but not domain- or
  codebase-specific internals. Expand acronyms and define unavoidable jargon (PID, VLA, action chunk, flow
  matching, RTC) the first time they appear. Prefer plain words over unnecessary domain jargon,
  acronyms, or single-letter variables (for example, *multi-robot setups* instead of *workcells*,
  *deadline scheduling* instead of *EDF*, and *4-step request* instead of *`K = 4`*), and avoid
  introducing one-off acronyms you never reuse.
- **Follow *The Elements of Style*.** Omit needless words. Keep sentences short—one idea per
  sentence, no long chained clauses or stacked modifiers. Prefer the active voice, definite
  statements, concrete terms, and parallel structure—including conceptual parallelism (pair terms at
  the same abstraction level, such as *denoising or flow-matching* rather than *denoising or ODE*).
  Avoid bare pronouns (`this`, `that`, `it`) when the antecedent could be ambiguous—pair them with
  a concrete noun (for example, *that goal* instead of *that*).
- **Be literal and skip incidental noise.** Avoid loose metaphors, fuzzy shorthand, or compressed
  labels (`flat`, `model churn`, `solo onboard robots`, `one token schema` instead of *one
  token-in, token-out interface*). Keep names and phrasing consistent across the post (do not switch
  between `S2/S1` and `Stage 0/Stage 1`, and check for duplicates when refining a phrase), lead each
  bullet with its exact claim, and drop minor details (such as parameter defaults) that do not
  advance the argument.
- **Start every section with a concise takeaway.** Open each section and subsection with 1–2 short
  sentences stating its main conclusion before diving into supporting bullets or details. Frame each
  problem generically first; use a specific model only as a concrete example, not as the general
  cause.
- **No real code—pseudocode is fine.** Explain ideas in prose, diagrams, and short pseudocode
  rather than pasting implementation code. Each section should make sense without opening external
  links; code links are evidence, not the explanation.
- **Pin code links to a commit**, never to `main`, for example
  `https://github.com/<org>/<repo>/blob/<sha>/path/to/file.py#L229`. Paths in active repos move.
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
