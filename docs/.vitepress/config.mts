import markdownItFootnote from 'markdown-it-footnote'
import { defineConfig } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'

// GitHub Pages serves the site from /<repo>/. Set BASE=/ for a custom domain.
const base = process.env.BASE ?? '/sglang-robotics-notes/'

const config = withMermaid(
  defineConfig({
    base,
    lang: 'en-US',
    title: 'SGLang Robotics Notes',
    description:
      'What it takes to serve Vision-Language-Action (VLA) policies to real robots, explored through SGLang.',
    cleanUrls: true,
    lastUpdated: true,
    markdown: {
      lineNumbers: true,
      config(md) {
        md.use(markdownItFootnote)
      },
    },
    themeConfig: {
      nav: [
        { text: 'Home', link: '/' },
        { text: 'Posts', link: '/posts/' },
        { text: 'Series plan', link: '/series' },
      ],
      sidebar: {
        '/posts/': [
          {
            text: 'Posts',
            items: [{ text: 'All posts', link: '/posts/' }],
          },
        ],
      },
      outline: [2, 3],
      search: { provider: 'local' },
      socialLinks: [
        { icon: 'github', link: 'https://github.com/sgl-project/sglang' },
      ],
    },
  }),
)

// Under pnpm's strict node_modules, vitepress-plugin-mermaid's bare transitive
// entries (dayjs, debug, etc.) can't be resolved from root; pre-bundle mermaid
// directly so its CJS deps (like dayjs) are converted to ESM in dev mode.
config.vite ??= {}
config.vite.optimizeDeps ??= {}
config.vite.optimizeDeps.include = ['mermaid']

export default config
