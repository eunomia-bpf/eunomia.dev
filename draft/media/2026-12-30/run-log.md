# Run log — 2026-12-30 content patrol

- Mode: manual `eunomia-content-patrol` run in `/workspaces/repository`
  (`eunomia-bpf/eunomia.dev`, `main`). Window opened at `2026-12-30T00:00Z`
  (LA 2026-12-29 16:00 PST) with an empty `.github/publisher/posts_queue.txt`.
- Child skills: `medium-publisher` (one publication, done by this run) and
  `eunomia-social-radar` (one dispatch, `SocialRadar20261230`, opened after the
  publish and fed `local://radar-brief-2026-12-30.md`). Per-platform monitoring
  detail is in `.github/publisher/media/community-feedback.md`
  (`### 2026-12-30`), not duplicated here.

## Published

- Medium: `docs/tutorials/29-sockops/README.md` →
  <https://medium.com/@yunwei356/ebpf-development-practices-accelerating-network-request-forwarding-with-sockops-72c96c0c6093>
  story `72c96c0c6093`, `publishStatus: public`,
  `publishedAt 1798589485106` = `2026-12-30T00:11:25.106Z` = LA 2026-12-29 16:11 PST
  (spent the LA 12-29 normal slot; the LA 12-01 catch-up slot stays unredeemed).
  API `canonicalUrl` empty, i.e. self-referential; tags `tutorial`/`ebpf`/`linux`.
  Channel: `.github/publisher/posts_queue.txt` → `publish-posts` run `52643416306`
  (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `db3fb4a07c0`);
  the queue was emptied by bot commit `eb9aff569ff`. Not a `排队` row — chosen from
  the ledger gap (Medium 82/128 at window open, this source first among the
  publishable English tutorial gaps), under the standing authorization.

## Artifacts

- `draft/media/2026-12-30/29-sockops/medium-upload.md` — 263 lines, 15,218 bytes,
  sha256 `e36d247d72dde99dfbcb6e8ae6b85185a26fbe19efc37ea5d84d466f984234d3`; equals
  the DEV artifact `draft/media/2026-11-29/29-sockops/devto.md` plus one duplicated
  H1 (`diff` is exactly `2a3,4`). The DEV artifact differs from the source in one
  line, `:21`, which makes the relative `merbridge.png` the absolute site asset —
  mechanically necessary on Medium too, so the URL stays absolute. Source unchanged
  since that DEV copy: 261 lines, 15,072 bytes, sha256
  `44d71a276ecd25b1dee8f7e0266991a08a319bd0399c5b7dcc844078cdc3e8a4`.
- `draft/media/2026-12-30/29-sockops/medium.md` — publisher record updated to the
  published/QA-passed state: selection and duplicate checks, artifact shape, feed
  QA result, carried checks, ledger state.
- `local://radar-brief-2026-12-30.md` — the radar's brief.

## Findings

- **A repo-wide stale-tree rollback was found mid-run and repaired forward.** Commit
  `9c60ae1aba2` ("docs(ebpf-qa): xdp-packet-loses-its-verified-checksum precedent
  wording", littlefisher, 2026-12-28 19:21 -0800, parent `8f1a123a468`) was committed
  from an old checkout and deleted 8,724 lines its message never mentions: every file
  in `.github/publisher/media` (ledgers, `community-feedback.md`, the checker),
  `draft/plan/publishing-queue.zh.md`, all December `draft/media/**` records and
  artifacts including today's `medium-upload.md`, three skill files
  (`eunomia-content-patrol`, `eunomia-social-radar`, `medium-publisher`),
  `.omp/config.yml`, `docs/reports/org/weekly/2026-12-{07,14,21}.md`, and it rolled
  the public contact email back from `team@eunomia.dev` (`f36409ffd41`, 2026-11-30) to
  `yusheng@eunomia.dev`. My first `git rebase origin/main` therefore deleted the
  upload from disk, and the first dispatch (run `52642296866`) failed before any API
  call with `Error: Post file not found` — no story was created, so there is no
  duplicate. The media workflow's paths were restored from the last good tree
  (`65d43ea997d`) in commit `db3fb4a07c0` — restored forward, not reverted, per the
  operator's rule — and the re-dispatch published. Deliberately not restored:
  `.github/data-analysis/latest.md` (a newer bot commit owns it), the
  `.agents/sources/agent-skills` gitlink (fixed later by `c5282cdb03e`), and the
  non-media site paths, which are filed instead as
  <https://github.com/eunomia-bpf/eunomia.dev/issues/239> for a person to decide.
  `media/README.md` now records the gotcha and the two checks that catch it.
- Feed body QA passed completely (13/13 code blocks line-for-line against 13 fences,
  8 headings in order and text, 3 tags, 0 tables, 0 leftover fences, 0 H1 in
  `content:encoded`, 9/9 content URLs identical to the artifact's and all 200,
  `pubDate` second-for-second with the API, 2,001 words,
  `&lt;bpf/bpf_helpers.h&gt;` intact; the merbridge image re-hosted on
  `cdn-images-1.medium.com`).
- One QA method fact came out of it, recorded in
  `.agents/skills/medium-publisher/SKILL.md`: the strip-markers-then-unescape rule is
  one-directional. Running the tag stripper on the plain-Markdown artifact side deletes
  real text — `#include <bpf/bpf_endian.h>` reads as `#include`, and
  `<<< ipv4 op = 4, port 18583 -->` disappears entirely — which produced two false
  block mismatches on the first pass. Normalize the feed side; compare artifact lines
  verbatim.
- Browser state: CDP 9222 healthy on the first probe (`Chrome/146.0.7680.31`), sixth
  consecutive run with no `runuser`/ownership repair; `omp.browser.headless` still
  fails `exit=21`, and CDP exposes one page target, so tab names isolate nothing. The
  working call from eval/JS is
  `browser.open({ name, url, app: { cdp_url: "http://127.0.0.1:9222" } })`.
- Two claims the radar raised today were refuted before they reached the ledger, and
  the evidence is worth keeping: DEV coverage is 88/128 with no publishable tutorial
  gap left (its 5 unmapped `docs/tutorials/*` paths are index/reference/sub-pages), not
  78/128 — 78/112 is Juejin's line; and all 86 unique DEV URLs the ledger carries
  return 200, so no DEV row is stale. DEV `3o09` was re-read twice (curl and visible
  DOM) as self-canonical, so the DEV-self canonical streak holds; its live page renders
  1 H1 / 3 H2 / 5 H3 / 13 `pre` / 0 tables, the re-hosted merbridge PNG decodes
  (`naturalWidth` 800), and it has 0 reactions and 0 comments.
- One monitoring-channel fact came from the radar and changes how a "no echo" reading is
  taken: Lobsters' term search stopped matching (`?q=eunomia` and `?q=bpftime` now return
  "0 results" while the controls `?q=linux`/`?q=container` return 23,305/133 and our own
  post `/s/6himy4` is live), so future runs must confirm an echo channel with a control
  query before reading a zero as absence. Same reasoning as the HN `tags=story,comment`
  trap the skill already records.

## Blockers

- Medium's public HTML surface was gated, then not (resolved inside the window). Nine
  loads showed the 258-character Cloudflare shell — profile 00:02Z and story page
  00:11Z / 00:27Z / 00:46Z by the patrol, five more by the radar at 00:52Z–01:02Z —
  while the API and the official feed answered normally from the same host, so it was a
  per-path/per-session challenge, not a story outage (series: 12-26 gated, 12-27
  readable, 12-28 gated, 12-29 self-cleared ~01:39Z, 12-30 self-cleared ~01:05Z, about
  63 minutes after the first blocked load). The radar closed every carried check on the
  load after it cleared: exact rendered title, exactly one `h1`,
  `link[rel=canonical]` = `og:url` = the story's own URL (sixth December story with no
  eunomia.dev canonical), 8 body headings = the source's 3 `##` + 5 `###`, 13 `pre`,
  0 tables, and the re-hosted merbridge image decoding at `naturalWidth` 699 — Medium
  serves it from `miro.medium.com`, a rewrite of the `cdn-images-1/max/1024` form, not a
  defect. Clap/response baseline taken at ~1 h: 0 / 0 for this story and for
  `29e6a9c6155e`, `800b4b1882f0`, `45aafc85f19f`, `4fcffcea43a9`, `16af5b79674d`, with
  `ff9bdd9268f3` flat at 7 claps / 1 response since 2026-12-25. The signed-out
  exact-title search, the one duplicate channel still unanswered at the end of the
  patrol's own window, answered at 01:13Z with this story as the only match. Nothing is
  carried from this run on Medium.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice on the same
  LA day, and no other platform is executable — all account surfaces are signed out
  (the radar re-confirmed Zhihu without `z_c0`, Juejin's generic login, DEV
  `/magic_links/new`, LinkedIn without `li_at`, X without `auth_token`, Medium keeping
  only `connect.sid`) and only `MEDIUM_API_KEY`/`DEV_TO_API_KEY` could carry a publish,
  neither present locally, so the secret-backed `publish-posts` workflow stays the only
  channel.

## Ledger

- `platforms/medium.json`: +1 `published` row, +1 `confirmed_source_urls` mapping
  (→ 83 of 128 target sources mapped), +1 `browser_observations`,
  `pending_verification` item 3 extended, `last_checked` → 2026-12-30.
- `published.md` (LF): new confirmed row for this story; coverage sentence
  82/128 → 83/128; `Last checked:` → 2026-12-30.
- `not-published.md` (CRLF): new 2026-12-30 paragraph; the 2026-11-29 paragraph's
  "Medium still has no copy of this source, and Medium stays unpublishable while
  `MEDIUM_API_KEY` is absent" clause corrected to point at this publication;
  `Last checked:` → 2026-12-30.
- `sources.json` and `media/README.md` summary dates → 2026-12-30; `media/README.md`
  gained the stale-tree gotcha; radar files (`community-feedback.md`, non-Medium
  `platforms/*.json`) written by the radar and committed separately.
- `python .github/publisher/media/check_media_ledger.py --show-missing` exits 0;
  Medium 83/128, 15 unmapped English tutorial paths, 10 of them publish candidates.

## Next concrete action

Publish `docs/tutorials/33-funclatency/README.md` to Medium on the next LA slot (LA
2026-12-30, which the daily cadence reaches at about `2026-12-31T00:0xZ`). Unlike
today, there is no local DEV artifact to build from — the DEV copy `2ogk`
(<https://dev.to/yunwei37/measuring-function-latency-with-ebpf-2ogk>) is public but
`draft/media/**` holds only the 2026-09-29 Juejin Chinese artifacts for this source —
so build `draft/media/2026-12-31/33-funclatency/medium-upload.md` from the source
(191 lines, 10,306 bytes, sha256 `03ec8031d72594ff…`) plus the duplicated H1, and
compare DEV's public `body_markdown` first in case it carries a repair the source does
not. After publishing, run the feed QA with both mechanics (feed `<br>`→newline,
strip-then-unescape on the feed side only), then keep re-navigating the story page until
the gate clears — on both 2026-12-29 and 2026-12-30 it lifted by itself inside the run,
at ~1.6 h and ~1.05 h after the first blocked load — because the visible-page checks are
the only way to close canonical, single-H1 and image-decode. The ~48 h clap re-read for
`72c96c0c6093` lands at about `2027-01-01T00:1xZ`, i.e. the run after next.
