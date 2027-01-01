# DEV publication record — ModelOS (2027-01-01)

- Source: `docs/blog/posts/modelos.md` — 106 lines, 14,094 bytes, sha256
  `97340d5ffb431359d97a4f3564dfb460a4118c648444150560b9fffc6e4da255` (as of `d5b0611c993`,
  2026-12-31). Canonical page: <https://eunomia.dev/blog/2026-12-30/modelos/>.
- Exact title: `ModelOS: what if the operating system managed models instead of processes?`
- Queue authority: the first `排队` row of `draft/plan/publishing-queue.zh.md`
  (`排队` DEV: `docs/blog/posts/modelos.md`, added 2026-12-31 with the post). It uses the
  LA 2026-12-31 normal slot; nothing had been published on that LA day before this run.
- Upload artifact: `draft/media/2027-01-01/modelos/devto.md` — 98 lines, 14,073 bytes, sha256
  `7611f8e3cdac2bbb6a82646519e31536b9d96c71fd412e7551f80e9bbc537305`. Against the source the
  diff is exactly two mechanical changes, the ones `not-published.md` named on 2026-12-31 as
  the reason the queue had been left empty:
  1. the three `imgs/modelos-*.png` links rewritten to
     `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/modelos-*.png` (each checked
     200 `image/png` before submission — 52,592 / 58,236 / 107,026 bytes, all three already
     deployed by the site);
  2. the single ` ```mermaid ` fence (a `flowchart LR` over the five ModelOS objects) replaced
     by one prose paragraph carrying the same seven edges: Model Image → Model Instance;
     Instance → Model Objects and Relocatable Canonical Program; Model Objects → VRAM / host
     RAM / NVMe behind 2 MiB GPU page tables; Program → Step; Step Policies → Step and to the
     tiers. The paragraph adds no claim the diagram did not carry.
     The Mermaid replacement is not a guess about DEV: three DEV articles that document
     Mermaid were read in the visible browser before submission, and every `mermaid` fence on
     them renders as a plain `<pre>` code block (`eric_dequ/mermaid-markdown-22i9` shows five
     such blocks; `mirzaleka/mermaidjs-sketching-diagrams-using-code-556b` even renders its
     `:::mermaid` directive literally). DEV does not draw Mermaid, so a raw fence would have
     published diagram source where the canonical page draws a figure. Rasterising the figure
     instead would have meant a new hosted asset, which is a `docs/**` change and outside the
     patrol's scope.
- Structure after the two changes: front matter and the H1 are stripped by `publish.py`, so the
  body starts at H2; 7 `##`, 0 `###`, 0 `####`, 0 fenced blocks left, 3 images, 0 tables,
  4 external links, `<!-- more -->` retained as a comment, 2,293 words.
- Tags: `ai`, `gpu`, `rust`, `linux` (four, the DEV maximum; all four are load-bearing in the
  article — LLM serving, NVIDIA GPU, a 67,328-line Rust kernel, the Linux serving host it
  replaces).
- `canonical_url`: not sent. `.github/publisher/publish.py` posts only `title`, `content`,
  `tags`, `is_draft`, `platforms`, so the article is self-canonical like every other
  workflow-published DEV post on this account. Recorded as a standing platform limitation, not
  a per-run choice.
- Pre-publication duplicate checks: `platforms/devto.json` (42 `published` rows, 82
  `confirmed_source_urls`) — 0 hits for the source or the title; `git log -S modelos --
  platforms/devto.json` — empty; `published.md` — 0 mentions of ModelOS; the public author list
  `https://dev.to/api/articles?username=yunwei37&per_page=100` — 95 articles, none with a
  ModelOS title or slug (newest is `5244715`, the 2026-12-12 CUPTI tutorial); DEV search for
  `ModelOS` — only Portuguese "modelos" posts by other authors, no third-party copy of this
  article.
- Channel: `.github/publisher/posts_queue.txt` → `publish-posts` workflow. Dry run
  `53060527751` (head `22b338fb944`, `platforms=devto`, `publish_count=1`) validated the entry
  and published nothing; the live run is `53060606254` (`dry_run=false`, `draft_only=false`,
  same head).

## Result and verification

- Run `53060606254` returned `success: true` at `2027-01-01T00:14:28Z` = LA 2026-12-31
  16:14:28 PST, which spends the LA 2026-12-31 normal slot: article `5427948`, slug
  `modelos-what-if-the-operating-system-managed-models-instead-of-processes-3jii`,
  <https://dev.to/yunwei37/modelos-what-if-the-operating-system-managed-models-instead-of-processes-3jii>,
  `language: en`, `reading_time_minutes: 9`, tags accepted as `ai, gpu, rust, linux`,
  `canonical_url` equal to DEV's own URL (self-referential, the workflow's standing
  behaviour), 0 reactions / 0 comments at creation, `cover_image: null`, and an
  auto-generated `description` and `social_image` taken from the TL;DR blockquote. The
  queue-clearing push landed as bot commit `5aaaada0140`.
- Body check against the artifact (`GET https://dev.to/api/articles/5427948`, 2027-01-01):
  re-running `publish.py`'s front-matter and first-H1 strip on `devto.md` yields 13,494
  characters, and DEV's public `body_markdown` is 13,494 characters and compares equal — an
  exact match, not a similarity ratio. The published body carries the three absolute
  `eunomia.dev/_content-assets` image URLs, 7 `##` headings and no other heading level,
  0 fenced blocks, 0 occurrences of `mermaid` or `flowchart`, and the prose fallback paragraph.
- Still open, visible page only: the three figures actually decoding through DEV's
  `media2.dev.to` wrapper, the rendered H2 hierarchy, `og:url`, and the first reaction and
  comment reading. Handed to the 2027-01-01 radar, which also re-checks the documented
  fresh-URL `404` window.
- QA state: published; API body check passed exactly; visible-page QA pending with the radar.
