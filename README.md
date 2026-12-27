# SGLang Robotics Notes

A blog series on learning and contributing to robot-policy (Vision-Language-Action) serving in
[SGLang](https://github.com/sgl-project/sglang).

- Site: VitePress, deployed to GitHub Pages by `.github/workflows/deploy.yml`
- Posts: `docs/posts/`
- Plan: `docs/series.md`
- How to write a post: `WRITING_TEMPLATE.md`

## Run locally

```bash
pnpm install
pnpm dev
```

Then open the URL it prints (by default `http://localhost:5173/sglang-robotics-notes/`).

## Build

```bash
pnpm build
pnpm preview
```

Set `BASE=/` when serving from a custom domain instead of `<user>.github.io/sglang-robotics-notes/`.
