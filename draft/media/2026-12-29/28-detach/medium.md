# Medium draft record — Running eBPF After Application Exits: The Lifecycle of eBPF Programs

- Source: `docs/tutorials/28-detach/README.md` (132 lines, 9,248 bytes, sha256
  `983b0e62…`); canonical page <https://eunomia.dev/tutorials/28-detach/> (200);
  Chinese copy <https://eunomia.dev/zh/tutorials/28-detach/> (200). The file has not
  changed in this repository since `34eb7423d73` (2025-10-06) — the same last change
  as tutorials 22 and 24 — so it is the source the DEV copy `fhk` was built from on
  2026-11-28. No upstream `bpf-developer-tutorial` clone exists in this checkout, so
  upstream was not re-diffed this run.
- Exact source title, unchanged: `Running eBPF After Application Exits: The Lifecycle
  of eBPF Programs` — identical to the DEV copy `fhk`. No subtitle, no cover (source
  has 0 images, 0 tables, 0 Mermaid).
- Upload artifact: `draft/media/2026-12-29/28-detach/medium-upload.md`
  (134 lines, 9,320 bytes, sha256 `c52dbfec…`) = the source plus one duplicated H1
  (`diff` = `2a3,4`, the 12-24/12-26/12-27/12-28 pattern).
  `.github/publisher/publish.py` moves the first H1 into the API `title` and strips it
  with the following blank lines, so the H1 that stays is the only heading the
  `content` carries; visible-page QA on 2026-12-27 showed Medium drops the body copy
  of a heading identical to the title, so the duplicate costs nothing and makes the
  body self-contained.
- This corrects one clause of the 2026-12-28 next-action note, which said the
  `28-detach` artifact "不需要再补一份 H1". That is the opposite of
  `medium-publisher`'s rule ("duplicate the H1 in the upload artifact … keep the
  duplicate in the artifact"), and every Medium artifact since 2026-12-13 carries the
  duplicate. What is true is that no *content* repair is needed here: DEV's artifact
  `draft/media/2026-11-28/28-detach/devto.md` is byte-identical to the current source
  (same sha256 `983b0e62…`, `diff` empty), unlike `24-hide`, where DEV's copy carried
  two real repairs. So the Medium body is necessarily identical to the DEV body.
- Structure baseline: 1 H1 (2 after the duplicate), 4 `##`, 1 `###`, 2 `####`,
  6 fenced blocks all labelled (1 `c`, 5 `bash`), 0 tables, 0 images, 0 relative
  links, 8 unique absolute URLs (12 occurrences), 0 `[a-z][.!?][A-Z]` fusions, no
  inline fence markers, no Mermaid, no footnote markers — so neither Medium API defect
  (flattened tables, bare Mermaid) applies and no line-break repair is needed.
- Source text is syndicated as-is. Two style oddities are in the source and in the
  DEV copy, and faithful long-form syndication does not silently rewrite them:
  `:45` "the programs and links has similar API" and `:89` "The code of This
  example". A source fix belongs upstream in `bpf-developer-tutorial`, which this
  checkout does not hold.
- Links preserved as in the source: the `src/28-detach` source-code autolink (twice,
  `:7` and `:89`), the closing `The original link of this article:
  <https://eunomia.dev/tutorials/28-detach>`, the two Markdown links in
  `References`/closing paragraph, and the three reference URLs (`bad-bpf`,
  BPF object-lifetime post, `bpfman.io` blog). No body text added.
- Tags: `ebpf`, `linux`, `tutorial` (three, the Medium maximum).
- Canonical relationship: none set. On this account the API returns an empty
  `canonicalUrl`, i.e. self-referential, as for every prior story; to be re-read
  from `link[rel=canonical]` and `og:url` after publishing.
- Duplicate check (five answering channels, all clean before publishing):
  `platforms/medium.json` has no `28-detach`/`Running eBPF After Application Exits`
  match in its 22 `published` rows or 78 `confirmed_source_urls`; `git log -S
  28-detach -- platforms/medium.json` is empty, so it never entered the ledger;
  `published.md` carries only the Chinese Juejin copy
  (`7691345821565141019`, 2026-10-02) and the DEV copy `fhk`; `not-published.md:103`
  states in terms that "Medium still has no copy of this source"; the account feed
  (10 items back to 2026-12-19, `lastBuildDate 2026-12-29T00:06:03Z`) lists no such
  title. Medium's signed-out `search/posts?q=` is the sixth channel and is gated by
  Cloudflare in this window, so it is recorded as unanswered rather than clean; the
  gap criterion already holds on the five that answered: on DEV since 2026-11-28,
  never on Medium.
- Gap evidence: `check_media_ledger.py --show-missing --platform medium --json` at
  window open reports Medium 81/128 mapped, 47 sources unpublished, and
  `docs/tutorials/28-detach/README.md` is the first publishable English tutorial in
  sequence (`18-further-reading` is an index page).
- Publication path: `.github/publisher/posts_queue.txt` → `publish-posts` workflow
  (secret-backed; there is no local `MEDIUM_API_KEY`), `platforms=medium`,
  `publish_count=1`, `draft_only=false`.
- QA state: pending — artifact inspected in full, public-page QA to be recorded
  after publication in `platforms/medium.json` and the queue section.
