# Medium prep record — eBPF Development Practices: Accelerating Network Request Forwarding with Sockops

Prepared by the 2026-12-29 patrol for the next LA slot (LA 2026-12-29, which the daily
cadence reaches at about `2026-12-30T00:0xZ`). Nothing is published from this record yet:
`.github/publisher/posts_queue.txt` is empty and the queue row is the next run's action.

- Source: `docs/tutorials/29-sockops/README.md` (261 lines, 15,072 bytes, sha256
  `44d71a276ecd25b1dee8f7e0266991a08a319bd0399c5b7dcc844078cdc3e8a4`) — re-verify this
  hash before publishing; `docs/tutorials/**` is synced from `bpf-developer-tutorial` and
  can move underneath this record.
- Upload artifact: `draft/media/2026-12-30/29-sockops/medium-upload.md` (263 lines,
  15,218 bytes, sha256 `e36d247d72dde99dfbcb6e8ae6b85185a26fbe19efc37ea5d84d466f984234d3`)
  = the DEV artifact `draft/media/2026-11-29/29-sockops/devto.md` (261 lines, 15,134
  bytes, sha256 `034b61bc1425d82799619de6d93e3d7980481cc8757cc411088798b5d02a9ec6`) plus
  one duplicated H1. `diff` between them is exactly `2a3,4`, the shape every Medium
  upload has had since 2026-12-13 (`medium-publisher`: the first H1 moves into the API
  `title`, and Medium drops a body heading identical to the title, so the copy is what
  keeps the visible heading).
- Why the DEV artifact is the base and not the source: the two differ in one line,
  `:21`, where DEV rewrites the relative image `![merbridge](merbridge.png)` to
  `https://eunomia.dev/_content-assets/docs/tutorials/29-sockops/merbridge.png`. That
  rewrite is mechanically necessary for Medium as well (a relative path resolves to
  Medium's host and 404s) and simultaneously repairs a source defect for any re-hosted
  copy, so the image URL stays absolute. No other delta exists; there is no content
  repair to carry and none to invent.
- Structure (measured on the upload, ignoring fenced blocks): 1 H1 (2 after the
  duplication), 3 H2, 5 H3, 0 H4, 13 labelled fences (13 closing bars), 1 image,
  0 tables, 0 Mermaid, 0 unattached reference links, 0 footnote markers, 10 URLs. Six
  lines in the source start with `# ` inside code fences (shell comments: `# Compile the
  bpf program with libbpf`, `# check if old program already loaded`, `# load and attach
  sock_ops program`, `# load and attach sk_msg program`, `# Three-way handshake`,
  `# Four-way termination`); they are not headings and must not be counted as them.
  Because there are no tables and no unattached reference links, Medium's two known API
  defects (table-to-image conversion, flattening of a reference into the preceding
  paragraph) do not apply to this article.
- Duplicate check: the ledger maps this source to DEV `3o09`
  (<https://dev.to/yunwei356/ebpf-development-practices-accelerating-network-request-forwarding-with-sockops-3o09>,
  2026-11-29), so a DEV copy has existed for a month while Medium has none —
  `check_media_ledger.py --show-missing --platform medium` lists it first among the
  publishable English tutorial gaps (82 of 128 mapped as of 2026-12-29). Re-run the
  duplicate sweep at publish time anyway: this source's path and title against
  `platforms/medium.json`, `git log -S 29-sockops -- platforms/medium.json`, and the
  account feed.
- Publication path: write one line to `.github/publisher/posts_queue.txt` naming
  `draft/media/2026-12-30/29-sockops/medium-upload.md` with tags `ebpf`, `linux`,
  `tutorial`, commit and push (no `[skip ci]` in the message), then dispatch
  `publish-posts` with `platforms=medium`, `publish_count=1`, `draft_only=false`. If
  `gh workflow run` prints `Error: failed to parse: value expected`, check `gh run list`
  before re-dispatching — the run is usually already created.
- QA state: **published and QA-passed, 2026-12-30**. `publish-posts` run `52643416306`
  published it at `2026-12-30T00:11:25.106Z` (LA 2026-12-29 16:11 PST, the LA 12-29 normal
  slot) as story `72c96c0c6093`
  (<https://medium.com/@yunwei356/ebpf-development-practices-accelerating-network-request-forwarding-with-sockops-72c96c0c6093>),
  `publishStatus: public`, tags `tutorial`/`ebpf`/`linux`, API `canonicalUrl` empty; the
  queue was cleared by bot commit `eb9aff569ff`. The earlier dispatch, run `52642296866`,
  failed before any API call with `Error: Post file not found` because stale-tree commit
  `9c60ae1aba2` had deleted this artifact from `main`; the media files were restored
  forward in `db3fb4a07c0`, so exactly one story exists (issue #239 records the rest).
  Feed body QA passed at `lastBuildDate Wed, 30 Dec 2026 00:18:44 GMT`, ~7 min after
  publication: newest item, `pubDate` second-for-second with the API, 3 tags, 13 `<pre>`
  equal to the 13 fences line-for-line (123 lines), 8 `<h4>` = the source's 3 `##` + 5
  `###` in order and text, 0 H1 in `<content:encoded>`, 0 tables, 0 leftover fences, 9
  content links identical to the artifact's 9 and all returning 200, 2,001 words,
  `&lt;bpf/bpf_helpers.h&gt;` intact. The merbridge image is re-hosted as
  `cdn-images-1.medium.com/max/1024/0*dB_dPRz0gviLPyU7.png`. The public page was gated
  for nine loads (00:02Z profile, 00:11Z/00:27Z/00:46Z story, five more 00:52Z–01:02Z)
  and cleared by itself at ~01:05Z; the radar's visible read then closed every carried
  check — exact title, exactly one `h1`, `link[rel=canonical]` = `og:url` = the story's
  own URL, 8 body headings = 3 `##` + 5 `###`, 13 `pre`, 0 tables, that image decoding at
  `naturalWidth` 699 (Medium serves it from `miro.medium.com`, a rewrite, not a defect),
  0 claps / 0 responses, and the signed-out exact-title search returning this story
  alone. Two mechanics confirmed again: the feed's `<pre>` needs `<br>`→newline and
  strip-then-unescape, and that strip must NOT be run on the plain Markdown artifact side
  (it eats `#include <bpf/bpf_endian.h>` and `<<< ipv4 op = 4, port 18583 -->`). Ledger
  written to `published.md`, `not-published.md`, `platforms/medium.json` and the
  2026-12-30 queue section.
