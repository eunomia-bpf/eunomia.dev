# Medium publication record — tutorial 35-user-ringbuf (prepared 2027-01-01, dispatched 2027-01-02)

- Source: `docs/tutorials/35-user-ringbuf/README.md` — 225 lines, 12,278 bytes,
  sha256 `56cde46786a5c8d3975a4cb87e62b682c9aadda894ecc1c79e15552c5a6e404b`, unchanged
  since `34eb7423d73` (2025-10-06). Canonical page:
  <https://eunomia.dev/tutorials/35-user-ringbuf/>.
- Exact title: `eBPF Development Practices: Asynchronously Send to Kernel with User Ring Buffer`
- Upload artifact: `draft/media/2027-01-01/35-user-ringbuf/medium-upload.md` — 227 lines,
  12,361 bytes, sha256
  `29539abefdbbf57edfd819507cd587e4dfcb6292eeaaf41fffc571b1539a0812`; equals the source plus
  one duplicated H1 (`diff` against the source is exactly `2a3,4`). The duplicate is what
  `publish.py` consumes as the API `title`; the copy that stays is the body's only heading.
- Structure baseline (source = artifact body): 1 H1 / 4 `##` / 4 `###` / 0 `####`, 6 fenced
  blocks (4 `c`, 1 `sh`, 1 `console`), 0 images, 0 tables, 0 Mermaid, 0 footnote markers,
  1,704 words. Expected feed shape after publish: 8 `<h4>` in order, 6 `<pre>` equal to the
  6 fences line-for-line, 0 tables, no H1 inside `content:encoded`, the only `img` the
  `medium.com/_/stat` pixel.
- Chosen over the DEV copy deliberately. DEV has this source published at
  <https://dev.to/yunwei37/ebpf-development-practices-asynchronously-send-to-kernel-with-user-ring-buffer-4fef>
  (article `1736324`, `published_at 2024-01-20T17:16:07Z`, DEV self-canonical), but no DEV
  artifact for it exists in this repository (`draft/media/2026-09-27/35-user-ringbuf/` holds
  only the Juejin Chinese `juejin.md` / `juejin-body.md`). Diffing DEV's public
  `body_markdown` (223 lines / 12,173 chars) against the current source gives exactly two
  differences, both in the source's favour: the source's H1 (DEV keeps the title separately)
  and the `> The complete source code: <https://github.com/eunomia-bpf/bpf-developer-tutorial/tree/main/src/35-user-ringbuf>`
  blockquote at `:9`, which DEV renders as the older merged sentence
  `… More detailed content can be found here: <https://eunomia.dev/tutorials/> The source code
  is open source in the <https://github.com/eunomia-bpf/bpf-developer-tutorial>.` That is a
  stale 2024 trace, not a repair, so the upload is built from the English source per the rule
  set on 2026-12-31.
- Pre-publication duplicate checks: `platforms/medium.json` (25 `published` rows, 81
  `confirmed_source_urls`) — 0 hits for the source path or the title; `git log -S
  35-user-ringbuf -- platforms/medium.json` — empty; `published.md` — only the Juejin Chinese
  copy `7689742195037110323` (from `README.zh.md`) and unrelated rows, no Medium row for this
  source; official account feed `medium.com/feed/@yunwei356` (200, `lastBuildDate Fri, 01 Jan
  2027 00:03:39 GMT`, 10 items back to tutorial 16-memleak) — no ring-buffer title; DEV search
  for the exact title — 12 ring-buffer-adjacent results by other authors, none carrying this
  title, so no third-party republication. The signed-out Medium `search/posts?q=` channel
  stayed behind the Cloudflare shell at 00:0xZ (Ray `a72d436378a1c52e`), recorded as
  unanswered rather than clean; it is to be re-read after publication.
- Tags: `ebpf`, `linux`, `tutorial` (three, the Medium maximum; same set as the tutorial
  series since 2026-12-18). `canonical_url` is not sent by `publish.py`, so the story is
  self-canonical like the twelve before it.
- Channel: `.github/publisher/posts_queue.txt` → `publish-posts` workflow
  (`platforms=medium`, `publish_count=1`, `draft_only=false`).
- Slot: LA 2027-01-01 normal slot (dispatched 2027-01-02 local +08 / 2027-01-01T19:50:31.736Z = LA 11:50 PST, before the usual 16:00 PST dispatch; LA 2026-12-31 slot was already spent by ModelOS DEV/Medium on 2027-01-01T00:1xZ). The 2027-01-02 radar found Juejin, Zhihu, X and LinkedIn all signed out in the visible profile, so the four queued ModelOS browser items were not executable and this no-login Medium gap-fill was the first eligible action.
- Published: `publish-posts` run 53190536519 (dry run 53190476669 first, head `da513d43729`) — story `5945577563cb`, `publishStatus: public`, `publishedAt` 1798833031736, <https://medium.com/@yunwei356/ebpf-development-practices-asynchronously-send-to-kernel-with-user-ring-buffer-5945577563cb>, queue cleared by bot commit `b4bb50a`.
- QA state: published, visible public-page QA passed (CDP 9222): exact H1, 8 `h3` (4 `##` + 4 `###`), 6 `pre`, self-referential `link[rel=canonical]` and `og:url`, tags Ebpf/Linux/Tutorial. Feed QA closed 2027-01-02T00:02:33Z: RSS newest, `pubDate` second-for-second, 8 `h4`, 6 `pre` content-equal modulo first-line dedent in 2 blocks.
