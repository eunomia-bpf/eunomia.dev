# Medium draft record — eBPF Practical Tutorial: Hiding Process or File Information

- Source: `docs/tutorials/24-hide/README.md` (431 lines, 21,738 bytes, sha256
  `cb926a89…`); canonical page <https://eunomia.dev/tutorials/24-hide/> (200);
  Chinese copy <https://eunomia.dev/zh/tutorials/24-hide/> (200). The file has not
  changed in this repository since `34eb7423d73` (2025-10-06) — the same commit
  that is the last change for tutorial 22 — so it is the source the DEV copy `2f6n`
  was built from on 2026-11-27. No upstream `bpf-developer-tutorial` clone exists
  in this checkout, so upstream was not re-diffed this run.
- Exact source title, unchanged: `eBPF Practical Tutorial: Hiding Process or File
  Information` — identical to the DEV copy `2f6n`. No subtitle, no cover (source
  has 0 images, 0 tables, 0 Mermaid).
- Upload artifact: `draft/media/2026-12-28/24-hide/medium-upload.md`
  (431 lines, 21,680 bytes, sha256 `889d8747…`) = the DEV artifact
  `draft/media/2026-11-27/24-hide/devto.md` (429 lines, 21,617 bytes, sha256
  `97504ac6…`) plus one duplicated H1 (`diff` = `2a3,4`, the 12-24/12-26/12-27
  pattern). `.github/publisher/publish.py` moves the first H1 into the API `title`
  and strips it with the following blank lines, so the H1 that stays is the only
  heading the `content` carries. Building on the DEV artifact rather than the
  source makes the two English copies necessarily say the same thing.
- Against the source the upload therefore differs in exactly three places
  (`diff` = `2a3,4` plus `368,369d369` plus `384c384`): the duplicated H1, and
  DEV's two real repairs — `README.md:368` carried an orphan sentence fragment
  ("and then print the corresponding message.") repeating the end of the paragraph
  at `:366`, and `README.md:384` had a broken link written
  `https: [//github.com/…](https://…)`, which DEV rewrote as the autolink
  `<https://github.com/eunomia-bpf/bpf-developer-tutorial/tree/main/src/24-hide>`.
  Both defects belong to the synced English source, so the repairs live in the
  artifact and not in `docs/tutorials/**`.
- Structure baseline: 1 H1 (2 after the duplicate), 4 `##`, 1 `###`, 0 `####`,
  14 fenced blocks all labelled (9 `c`, 3 `console`, 1 `bash`, 1 `sh`), 0 tables,
  0 images, 0 relative links, 4 absolute URLs, 0 `[a-z][.!?][A-Z]` fusions, no
  Mermaid, no footnote markers — so neither Medium API defect (flattened tables,
  bare Mermaid) applies and no line-break repair is needed.
- Links preserved as in the source: the `src/24-hide` source-code autolink, the
  closing `The original link of this article: <https://eunomia.dev/tutorials/24-hide>`,
  and the closing paragraph's two Markdown links to the tutorial repository and
  `https://eunomia.dev/zh/tutorials/`. No body text added.
- Tags: `ebpf`, `linux`, `tutorial` (three, the Medium maximum).
- Canonical relationship: none set. On this account the API returns an empty
  `canonicalUrl`, i.e. self-referential, as for every prior story; to be re-read
  from `link[rel=canonical]` and `og:url` after publishing.
- Duplicate check (six channels, all clean before publishing):
  `platforms/medium.json` has no `24-hide`/`Hiding Process` match anywhere in its
  21 `published` rows, 77 `confirmed_source_urls` or 24 `browser_observations`
  (walked over every string in the file, 0 hits); `git log -S 24-hide --
  platforms/medium.json` is empty, so it never entered the ledger; `published.md`
  carries only the Chinese Zhihu (`p/844517570`), Chinese Juejin
  (`7692741078310912027`) and DEV `2f6n` copies; `not-published.md:118` states in
  terms that "Medium still has no copy of this"; the account feed (10 items back
  to 2026-12-18) lists no such title. Medium's signed-out
  `search/posts?q="Hiding Process or File Information"` and the profile list both
  stayed behind the Cloudflare interstitial in this window, so that sixth channel
  is recorded as unanswered rather than clean; the gap criterion already holds on
  the five that answered: on DEV since 2026-11-27, never on Medium.
- Publication path: `.github/publisher/posts_queue.txt` → `publish-posts`
  workflow (secret-backed; there is no local `MEDIUM_API_KEY`),
  `platforms=medium`, `publish_count=1`, `draft_only=false`.
- QA state: pending — artifact inspected in full, public-page QA to be recorded
  after publication in `platforms/medium.json` and the queue section.
