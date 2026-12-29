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
- QA state: published and body-QA-passed; public-page QA carried. Story `29e6a9c6155e`
  went public at `2026-12-29T00:12:43.804Z` (LA 2026-12-28 16:12 PST, LA 12-28 normal
  slot) through `publish-posts` run `52414749659` (head `da702cbac84`; queue cleared by
  bot commit `73581ae8ce0`). The official feed (build `00:21:30Z`, ~9 min later) served
  it as the newest item with `pubDate` second-for-second against the API, 3 tags, 6 `pre`
  equal line-for-line to the artifact's 6 fences (40 lines), 7 `h4` = the artifact's
  4 `##` + 1 `###` + 2 `####`, 0 tables, 0 residual fences, only the `/_/stat` pixel,
  1,287 words, and 8 content URLs identical to the artifact's 8 unique URLs. A feed
  `pre` block separates its lines with `<br>`, never newlines — that lesson is now in
  `medium-publisher`; comparing before converting produced a false mismatch on the
  32-line C block and two `bash` blocks.
- Public page: checked inside this window, nothing carried. The page sat behind the Cloudflare interstitial from
  00:13Z (seventeen loads of the story URL plus one each of `/p/29e6a9c6155e`, `/@yunwei356` and signed-out
  `search/posts?q="<exact title>"`, all showing the 258-character "Performing security verification" shell) and cleared
  on its own at ~01:39Z, when `eunomia-social-radar` read the rendered title, `h1`, `link[rel=canonical]` and `og:url` of
  all five December stories as self-referential to their own medium.com URLs - no eunomia.dev canonical on any - with
  claps/responses 0/0 here, 0/0 for `800b4b1882f0` (~25.5 h, first mature reading), 0/0 for `45aafc85f19f` and
  `4fcffcea43a9`, and 7 claps / 1 response for `ff9bdd9268f3` (flat since 2026-12-25). Signed-out search for the exact
  title answered at 01:45Z with exactly one post, this one, so the sixth duplicate channel is clean too.
- Links: all three `References` targets are live. `https://facebookmicrosites.github.io/bpf/blog/2018/08/31/object-lifetime.html` returns 200, and `https://bpfman.io/main/blog/2023/09/07/bpfman-a-novel-way-to-manage-ebpf`
  returns 200 through a 301 to its trailing-slash form. Both slash-dated forms are what this source itself carries at
  `README.md:129-130`, verified byte-level, so no upstream repair is needed. A retraction: an interim claim earlier in this
  run said the two were 404 because the date path was hyphenated. That was wrong - the hyphenated URLs came from
  transcribing collapsed display output, which renders `/2018/08/31/` as `2018-08-31`, and the radar's byte-level check
  caught it. The rule that survives: compare a URL's bytes, not its rendered text, before declaring it dead
  (`community-feedback.md:59` is the same class).
- Ledger written in the same run: `platforms/medium.json` (+1 `published` row, +1
  `confirmed_source_urls` mapping, +1 `browser_observations`, `pending_verification`
  item 3 extended, `last_checked` → 2026-12-29), `sources.json`, `published.md` (LF, one
  new row, 81/128 → 82/128), `not-published.md` (CRLF, new 12-29 paragraph plus the
  2026-11-28 "Medium still has no copy" clause corrected), and `media/README.md` summary
  dates. `check_media_ledger.py --show-missing` exits 0 at 82/128 with 16 unmapped
  tutorial paths, 11 of them publish candidates, next `29-sockops`.
