# Medium prep record — Measuring Function Latency with eBPF

Prepared by the 2026-12-31 patrol for the LA 2026-12-30 slot, which the daily cadence
reaches at about `2026-12-31T00:0xZ`. Nothing is published from this record until
`publish-posts` runs.

- Source: `docs/tutorials/33-funclatency/README.md` (191 lines, 10,306 bytes, sha256
  `03ec8031d72594ff88f9978981929915eabd4023499514f4296945ea6e736eb3`), last touched by
  `34eb7423d73` (the same stale-tree commit that last touched `24-hide` and `28-detach`),
  so this is the copy every other re-hosted version was built from.
- Upload artifact: `draft/media/2026-12-31/33-funclatency/medium-upload.md` (193 lines,
  10,346 bytes, sha256 `735dd05f31a88d95617c14435d8644817e2e6431aed20ee55a81fc2e47983342`)
  = the source plus one duplicated H1; `diff` against the source is exactly `2a3,4`, the
  shape every Medium upload has had since 2026-12-13 (`medium-publisher`: the first H1
  moves into the API `title`, and Medium drops a body heading identical to the title, so
  the copy is what keeps the visible heading).
- Why the source is the base here and not the DEV artifact, unlike 2026-12-28/29/30: there
  is no DEV artifact for this tutorial in the repository. `devto.json:763` maps the source to
  DEV `2ogk` <https://dev.to/yunwei37/measuring-function-latency-with-ebpf-2ogk>, and its
  public `body_markdown` (article id `2020904`, 10,186 characters, fetched over DEV's public
  read API with a browser user agent) differs from the source in exactly one place: DEV
  omits the `> The complete source code: <…/tree/main/src/33-funclatency>` blockquote that
  the source carries at `:7`. That is a DEV-side omission, not a repair, so it is not
  carried; nothing else differs and there is no mechanical fix to copy. Two corrections to
  the 2026-12-30 queue note follow from the same read: the article id is `2020904`, not
  `5141742` (that id is `3o09`, the 29-sockops copy), and DEV published it
  `2024-09-30T17:47:47Z`, not `2026-12-05`.
- Structure (measured on the upload, headings counted outside fenced blocks): 2 H1 (1 real
  + the duplicate), 5 H2, 3 H3, 0 H4, 3 labelled fences (1 `c`, 2 `console`; 3 closing
  bars), 0 images, 0 tables, 0 Mermaid, 0 footnote markers, 1,282 words, 6 unique URLs
  (`bpftime`, the `tree/main/src/33-funclatency` source-code link, the
  `blob/main/src/33-funclatency` "source code" line, `bpf-developer-tutorial`,
  `eunomia.dev/tutorials/`, `iovisor/bcc/…/funclatency.c`). Two lines inside fences start
  with `# ` (`# ./funclatency …`, `# sudo ./funclatency -u vfs_read`); they are shell
  prompts, not headings.
- Known-defect check: Medium's table-to-image defect does not apply (0 tables). The stuck
  sentence here is a **source** defect, not a Medium conversion defect — `:7` of the
  Conclusion reads `This` on its own line, a blank line, then ` blog post covered …`, so
  the upload carries `:187` and `:189` as two paragraphs. Faithful syndication preserves
  it; verify on the public page that Medium renders the same split and record it against
  the source, not against the API. The two `References`-style links on `:191` are complete
  Markdown links on one line, so nothing is unattached.
- Duplicate check (all six channels clean before dispatch): `platforms/medium.json` has 0
  occurrences of `funclatency` or the title; `git log -S 33-funclatency --
  platforms/medium.json` is empty; `published.md` carries only the Chinese copies (Zhihu
  `p/844517627`, Juejin `7690830871915216922`), no Medium row;
  `check_media_ledger.py --show-missing --platform medium --json` (83/128, 45 missing) lists
  `docs/tutorials/33-funclatency/README.md` as the first publishable English tutorial gap —
  ahead of it sit only `18-further-reading` (a directory page) and, behind it, the same
  index/sub-page exclusions as the previous runs. Re-check the account feed and the
  signed-out exact-title search before and after publishing.
- Publication path: write one line to `.github/publisher/posts_queue.txt` naming
  `draft/media/2026-12-31/33-funclatency/medium-upload.md` with tags `ebpf`, `linux`,
  `tutorial`, commit and push (no `[skip ci]` in the message), then dispatch
  `publish-posts` with `platforms=medium`, `publish_count=1`, `draft_only=false`. If
  `gh workflow run` prints `Error: failed to parse: value expected`, check `gh run list`
  before re-dispatching — the run is usually already created.
- QA state: pending. Feed body QA runs against `medium.com/feed/@yunwei356` (strip tags
  then unescape, `<br>` → newline on the feed side only; never run the stripper over this
  plain-Markdown artifact). Public-page QA (exact title, one `h1`,
  `link[rel=canonical]`/`og:url`, heading and `pre` counts, the `This` split, claps and
  responses, signed-out exact-title search) belongs to this run's `eunomia-social-radar`.
