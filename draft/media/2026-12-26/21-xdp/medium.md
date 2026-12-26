# Medium draft record — eBPF Tutorial by Example 21: Programmable Packet Processing with XDP

- Source: `docs/tutorials/21-xdp/README.md` (165 lines, 11,037 bytes, sha256
  `7324438eb21…`); canonical page <https://eunomia.dev/tutorials/21-xdp/>; Chinese
  copy <https://eunomia.dev/zh/tutorials/21-xdp/>. The local source is
  byte-identical to upstream `bpf-developer-tutorial/src/21-xdp/README.md`
  (same sha256), so nothing changed since the DEV copy was made.
- Exact source title, unchanged: `eBPF Tutorial by Example 21: Programmable
  Packet Processing with XDP`. No subtitle, no cover (source has 0 images,
  0 tables, 0 Mermaid).
- Upload artifact: `draft/media/2026-12-26/21-xdp/medium-upload.md` (167 lines,
  11,107 bytes, sha256 `df23dfca…`) = the source plus one duplicated H1
  (`diff` = `2a3,4`, the 12-24 pattern). `.github/publisher/publish.py` moves
  the first H1 into the API `title` and strips it with the following blank
  lines, so the H1 that stays is the only heading the `content` carries.
- Relationship to the existing DEV copy
  <https://dev.to/yunwei37/ebpf-tutorial-by-example-21-programmable-packet-processing-with-xdp-47f7>
  (article id `2021029`, public since `2024-09-30T20:51:06Z`): the DEV
  `body_markdown` differs from the H1-stripped source in exactly two places —
  it keeps its own H1 (2024 API path) and it omits the source's
  `> The complete source code: <…/src/21-xdp>` blockquote. This Medium upload
  is a faithful copy of the current source, so it carries the blockquote — the
  same line every Medium tutorial upload since 16 (16/17/19/20) preserves.
  No source repair was needed.
- Structure baseline: 1 H1, 7 `##`, 6 `###`, 6 fenced blocks (labels `C`, `C`,
  `console`, `console`, `console`, `console`), 0 tables, 0 images, 0 relative
  links, 13 absolute URLs, 0 `[a-z][.!?][A-Z]` fusions, no Mermaid — so neither
  Medium API defect (flattened tables, bare Mermaid) applies and no
  line-break repair is needed. The `docker run -it -v \`pwd\`/…` line carries
  2 inline backticks, as in 20-tc, which passed byte-equal.
- Links preserved as in the source: the `bpf-developer-tutorial` `src/21-xdp`
  source-code link and the closing `The original link of this article:`
  eunomia.dev link. No body text added.
- Tags: `ebpf`, `linux`, `tutorial` (three, the Medium maximum).
- Canonical relationship: none set. On this account the API returns an empty
  `canonicalUrl`, i.e. self-referential, as recorded for every prior story;
  the field is re-read from the public page after publishing.
- Duplicate check (four channels, all clean before publishing):
  `platforms/medium.json` has no `21-xdp`/`47f7`/`programmable-packet` hit
  (its two `xdp` matches are the distinct 41-xdp-tcpdump and 46-xdp-test
  rows); `git log -S 21-xdp -- platforms/medium.json` is empty, so it never
  entered the ledger; `published.md` holds only the Chinese Zhihu
  (`p/638850432`) and Juejin (`7693018382872330278`) copies of this tutorial;
  the account RSS (10 items, `lastBuildDate 2026-12-26T00:03:33Z`) lists no
  XDP title. The gap criterion holds: on DEV since 2024-09-30, never on Medium.
- Publication path: `.github/publisher/posts_queue.txt` → `publish-posts`
  workflow (secret-backed; there is no local `MEDIUM_API_KEY`),
  `platforms=medium`, `publish_count=1`, `draft_only=false`.
- QA state: pending — public-page QA and the ledger row are recorded in the
  2026-12-26 queue section and `platforms/medium.json`.
