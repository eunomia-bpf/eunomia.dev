# Medium draft record — eBPF Tutorial by Example: Using eBPF Programs on Android

- Source: `docs/tutorials/22-android/README.md` (152 lines, 12,652 bytes, sha256
  `25247e16978a…`); canonical page <https://eunomia.dev/tutorials/22-android/>;
  Chinese copy <https://eunomia.dev/zh/tutorials/22-android/>. The file has not
  changed in this repository since `34eb7423d73` (2025-10-06), i.e. it is the
  same source the DEV copy was built from on 2026-11-26. No upstream
  `bpf-developer-tutorial` clone exists in this checkout, so upstream was not
  re-diffed this run; the 2026-11-26 DEV row recorded the two as byte-identical.
- Exact source title, unchanged: `eBPF Tutorial by Example: Using eBPF Programs
  on Android`. This is the one tutorial in the series whose H1 carries no number,
  so the Medium title has none either — same as the DEV copy `cj2`. No subtitle,
  no cover (source has 0 images, 0 tables, 0 Mermaid).
- Upload artifact: `draft/media/2026-12-27/22-android/medium-upload.md`
  (155 lines, 12,716 bytes, sha256 `caa0cc25…`) = the DEV artifact
  `draft/media/2026-11-26/22-android/devto.md` (153 lines, 12,656 bytes, sha256
  `c560658b…`) plus one duplicated H1 (`diff` = `2a3,4`, the 12-24/12-26 pattern).
  `.github/publisher/publish.py` moves the first H1 into the API `title` and
  strips it with the following blank lines, so the H1 that stays is the only
  heading the `content` carries. Building on the DEV artifact rather than the
  source makes the two English copies necessarily say the same thing.
- Against the source the upload therefore differs in exactly two places
  (`diff` = `2a3,4` plus `44c46,47`): the duplicated H1, and DEV's real repair of
  `README.md:44`, where two list rows are fused as
  ``... /data/eadb/deb.tar.gz``+ ``rm -r /data/local/tmp/assets`` so the `rm` row
  never became its own bullet (`README.zh.md:42-43` keeps both separate). The
  fusion is a property of the synced English source, so the repair lives in the
  artifact and not in `docs/tutorials/**`.
- Structure baseline: 1 H1 (2 after the duplicate), 7 `##`, 1 `###`, 2 `####`,
  4 fenced blocks (all labelled `console`), 0 tables, 0 images, 0 relative links,
  15 absolute URLs, 0 `[a-z][.!?][A-Z]` fusions, no Mermaid — so neither Medium
  API defect (flattened tables, bare Mermaid) applies and no line-break repair is
  needed.
- Known source characteristic, recorded and not changed: three literal footnote
  markers (`[^WeiShu]` at `:10`, `[^Google]` at `:12`, `[^SeeFlowerX]` in the
  `## Environment Setup[^SeeFlowerX]` heading at `:31`) with no footnote
  definitions. They render literally on the canonical site, on DEV `cj2`, and
  they were re-checked on the Medium public page after publishing. Adding
  definitions would change the source, which the Chinese copy does not have.
- Links preserved as in the source: the `bpf-developer-tutorial` `src/22-android`
  source-code link and the closing `The original link of this article:`
  eunomia.dev link. No body text added.
- Tags: `ebpf`, `linux`, `tutorial` (three, the Medium maximum).
- Canonical relationship: none set. On this account the API returns an empty
  `canonicalUrl`, i.e. self-referential, as for every prior story; re-read from
  `link[rel=canonical]` and `og:url` after publishing, both self-referential.
- Duplicate check (five channels, all clean before publishing):
  `platforms/medium.json` had no `android` match in its 20 `published` rows or
  its 76 `confirmed_source_urls`; `git log -S 22-android -- platforms/medium.json`
  is empty, so it never entered the ledger; `published.md` held only the Chinese
  Zhihu (`p/633818828`) and Juejin (`7692860578532933642`) copies plus the DEV
  `cj2` copy; the account feed (10 items back to `2026-12-14`) listed no such
  title; Medium's signed-out `search/posts?q="Using eBPF Programs on Android"`
  returned 0 story results. The gap criterion holds: on DEV since 2026-11-26,
  never on Medium. This also corrects `not-published.md`, whose 2026-11-26
  paragraph claimed the Medium copy "was confirmed earlier".
- Publication path: `.github/publisher/posts_queue.txt` → `publish-posts`
  workflow (secret-backed; there is no local `MEDIUM_API_KEY`),
  `platforms=medium`, `publish_count=1`, `draft_only=false`.
- QA state: done. Story `45aafc85f19f` is public; feed and visible-page QA, and
  the ledger row, are recorded in the 2026-12-27 queue section and
  `platforms/medium.json`.
