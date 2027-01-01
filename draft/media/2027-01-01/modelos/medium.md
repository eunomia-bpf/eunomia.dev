# Medium publication record — ModelOS (2027-01-01)

- Source: `docs/blog/posts/modelos.md` — 106 lines, 14,094 bytes, sha256
  `97340d5ffb431359d97a4f3564dfb460a4118c648444150560b9fffc6e4da255` (as of `d5b0611c993`,
  2026-12-31). Canonical page: <https://eunomia.dev/blog/2026-12-30/modelos/>.
- Exact title: `ModelOS: what if the operating system managed models instead of processes?`
- Queue authority: the second `排队` row of `draft/plan/publishing-queue.zh.md`
  (`排队` Medium: `docs/blog/posts/modelos.md`). Slot accounting: DEV took the LA 2026-12-31
  normal slot at 00:14:28Z, so this publication redeems the one catch-up slot still open since
  LA 2026-12-01 — that slot had been unredeemed for a month only because Medium could not
  publish twice on one LA day and no second platform was executable
  (`draft/media/2026-12-03/run-log.md:55`, "需一个有资格的第二个平台"). Different platforms,
  so the one-per-platform-per-LA-day rule holds.
- Upload artifact: `draft/media/2027-01-01/modelos/medium-upload.md` — 100 lines, 14,151 bytes,
  sha256 `86abbbfcb5bd3d13ca7a549446982bb5ca5387441d5e2366f8d1b8d56898da45` = the DEV artifact
  plus one duplicated H1 (`diff` = `8a9,10`), which is the usual shape. The DEV artifact in turn
  differs from the source in exactly two mechanical ways, both named by `not-published.md` on
  2026-12-31 as the reason the queue had been left empty: the three `imgs/modelos-*.png` links
  rewritten to `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/modelos-*.png`
  (all three 200 `image/png` before submission), and the one ` ```mermaid ` flowchart replaced
  by the prose paragraph beginning "The relations between them form a graph:", which carries
  the same seven edges and adds no claim. Medium is the documented case where Mermaid does not
  render, and DEV was measured the same way on 2027-01-01 (three DEV posts showing Mermaid
  fences as plain `<pre>`), so one fallback text serves both platforms.
- Result (`publish-posts` run `53060927354`, `platforms=medium`, `publish_count=1`,
  `draft_only=false`, head `ec23c420c83`; dry run `53060839909` validated the same entry first):
  story `0d7acaf8babd`, `publishStatus: public`,
  `publishedAt 1798762625695` = `2027-01-01T00:17:05.695Z` = LA 2026-12-31 16:17:05 PST,
  <https://medium.com/@yunwei356/modelos-what-if-the-operating-system-managed-models-instead-of-processes-0d7acaf8babd>.
  Tags requested `ai`/`gpu`/`rust`, returned `gpu`/`ai`/`rust` — same set. `canonicalUrl` empty,
  i.e. self-referential, as with every story this workflow has created. The bot commit
  `Published post and updated queue [skip ci]` emptied the queue again.
- Pre-publication duplicate checks: `platforms/medium.json` (25 `published` rows, 81 mapped
  sources) — 0 hits; `git log -S modelos -- platforms/medium.json` — empty; `published.md` — 0
  mentions; official feed at 00:05Z (10 items back to tutorial 16-memleak) — no ModelOS entry.
  The signed-out `search/posts?q=` channel sat behind the Cloudflare shell (Ray
  `a72d436378a1c52e`) and is recorded as unanswered, not clean; the radar re-reads it.
- Feed body QA (official RSS, `lastBuildDate Fri, 01 Jan 2027 00:23:27 GMT`, ~6 min after
  publication): this story is the newest item, `pubDate Fri, 01 Jan 2027 00:17:05 GMT` equal to
  the API second for second, categories `gpu`/`ai`/`rust`. Shape: 0 `h1` / 0 `h2` / 0 `h3` and
  exactly 7 `h4`, which are the artifact's 7 `##` in source order (the feed flattens every
  heading to `h4`); 1 `blockquote` (the TL;DR); 0 `pre`; 0 tables; 0 `flowchart` and 0 ``` ```
  residue, so the Mermaid substitution left nothing behind. The 3 content images are all
  re-hosted — `cdn-images-1.medium.com/max/757/0*vlIAXsGaa7_vgNqd.png`,
  `max/696/0*csoOrgTk0OssLk7k.png`, `max/856/0*Wu4x56-EkPdUvWja.png`, each 200 `image/png` at
  53,321 / 58,626 / 107,239 bytes against the site's 52,592 / 58,236 / 107,026, i.e. the same
  three figures re-encoded — plus the `medium.com/_/stat` tracking pixel as the only other
  `img`. The 4 content links are exactly the artifact's 4 external URLs (arXiv 2612.35986,
  `github.com/yunwei37/modelos`, its `ARTIFACT.md`, its
  `results/arxiv-2612.35986-summary.json`) and all four returned 200 on 2027-01-01. Completeness:
  all 39 body paragraphs of the artifact were found in `content:encoded` when both sides are
  canonicalised to alphanumerics and compared in 55-character chunks; the raw word difference
  (2,222 rendered against 2,301 in the Markdown file) is entirely front matter, the two H1
  copies, the `<!-- more -->` comment, image alt text and Markdown syntax, all of which are
  markup rather than body.
- Still open, visible page only: exactly one `h1`, `link[rel=canonical]` = `og:url`, the
  rendered heading list, the three figures decoding in the page, first clap/response reading,
  and the signed-out exact-title search. The Medium HTML surface has been gated on most
  December days while the API and feed answered, so these are carried by the radar, which keeps
  re-navigating until the gate clears.
- QA state: published; feed QA passed in full; visible-page QA handed to the 2027-01-01 radar.
