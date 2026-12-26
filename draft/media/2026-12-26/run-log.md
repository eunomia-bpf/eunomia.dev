# Run log — 2026-12-26

## Mode

Manual patrol run, window opened `2026-12-26T00:00Z` (= LA 2026-12-25 16:00 PST).
Child skill invoked: `eunomia-social-radar` (one run, window
`2026-12-25T00:01Z` → `2026-12-26T00:30Z`, checkpoint appended to
`.github/publisher/media/community-feedback.md`). Medium ran on the documented
secret-backed `publish-posts` API path, Medium's only login-free channel; no other
publisher was executable today.

## Published

- Medium tutorial 21 —
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-21-programmable-packet-processing-with-xdp-4fcffcea43a9>
  (story id `4fcffcea43a9`, `publishStatus: public`, `publishedAt 1798244256718`
  = `2026-12-26T00:17:36.718Z` = LA 2026-12-25 16:17 PST, spent the LA 12-25
  normal slot). `publish-posts` run `51869672318`, head `a0655af00cd`; queue
  cleared by bot commit `f849f63c332`. No replies, reposts or other social actions
  taken.

## Prepared artifact

- `draft/media/2026-12-26/21-xdp/medium-upload.md` (167 lines, 11,107 bytes,
  sha256 `df23dfca…`) = the source (165 lines, 11,035 bytes, sha256
  `7324438eb21…`, byte-identical to upstream
  `bpf-developer-tutorial/src/21-xdp/README.md`) plus one duplicated H1
  (`diff` = `2a3,4`). The source is structurally clean (1 H1 / 7 `##` / 6 `###` /
  6 fences, 0 tables / 0 images / 0 Mermaid / 0 relative links / 0 fused
  sentences), so no repair was needed.
- `draft/media/2026-12-26/21-xdp/medium.md` — the publisher skill's draft record
  (title, source, tags, canonical relationship, structure baseline, QA state).

## Ledger result

`platforms/medium.json`: +1 `published` row (20), +1 `confirmed_source_urls`
mapping (76), +1 `browser_observations` (23), `last_checked` → 2026-12-26; the
file was verified to round-trip under `json.dumps(indent=2, ensure_ascii=False)` +
final newline before writing. Radar side: `devto.json`/`hackernews.json`/`x.json`
+1 observation each, `linkedin.json` +2 (per-post schema), all `last_checked` →
2026-12-26. Summary dates `sources.json`, `published.md` (LF, one new Medium row,
"maps 79 of 128"), `not-published.md` (CRLF, new 12-26 paragraph plus the stale
Medium status row corrected) and `media/README.md` all → 2026-12-26.
`check_media_ledger.py --show-missing` exit 0; Medium coverage 78/128 → 79/128,
14 publishable tutorial gaps left, next `22-android`.

Two snapshot corrections in the same commit:

- `not-published.md`'s "Additional Platform Status" Medium row still named
  `bpf-gpu-server` (2026-11-03) as "the newest confirmed Medium item" — eleven
  publishes stale (two December stories plus the nine-tutorial series); now names
  tutorial 21 with the API-import defects kept as historical context for the
  pre-series stories.
- The 12-25 radar checkpoint prose carried the mistyped X id
  `2122011756636635955` (404s); the ledger URL `2122011756633665955` is alive and
  flat. Correction recorded in `x.json` and in today's radar checkpoint.

## Session state

CDP `127.0.0.1:9222` was healthy at window open (`Chrome/146.0.7680.31`), the
12-22/12-25 `runuser` fix held, no repair needed. The default
`omp.browser.headless` daemon is still `failed exit=21`, which keeps the
ecosia/google/mojeek `web_search` providers down. Login matrix and the rest of
the platform state are in the radar checkpoint; `MEDIUM_API_KEY` and
`DEV_TO_API_KEY` are absent locally (`env` match count 0), so the workflow stays
the only Medium and DEV channel.

## Findings worth acting on

- Post-publish QA passed on both channels with the story hours old: the feed
  (newest item, `pubDate` second-for-second with the API, 6 `<pre>` byte-equal,
  13 `<h4>`, 0 tables, 0 residual fences, only the `/_/stat` pixel, 1,418 words,
  12 links live) and the visible page (first load rendered unchallenged, exact
  h1, 13 h3, 6 `pre`, self-canonical). The clap/response baseline for this story
  is 0/0 (counters omitted at zero, the established reading).
- The clap channel inverted again: every guest story/profile read for the older
  stories hit the Cloudflare interstitial and never cleared, while the feed
  served 200 throughout — the December clap growth for tutorials 16/19/20 stays
  unread. The channel is client-path-gated at Medium's will; read on the first
  unchallenged load, never by retrying into the challenge.
- `web_search` partially recovered: the tutorial 20/19 title queries answered
  (only own surfaces, forks, the `tsecurity.de` mirror and the
  `kingvintagemuseum.org` content-farm remix — no new independent echo), the
  tutorial 17 title query failed on every provider that answered the others, and
  three providers stayed down with the daemon. Echo detection for tutorial 21
  starts next run.
- GitHub's window held two real items: `rainman456/aegis-vx` (new third-party
  Rust guest flight recorder using bpftime as its optional interpreter backend,
  `#5` merged) and `datrail/railbench#40` closed `2026-12-25T05:08:27Z` — the
  first published AgentSight capture-cost measurement. Both adoption, no reply
  due. The live asks stay engineering: merge `agentsight#329`, rebase and land
  the `ubpf` PRs (`#846`'s `sh_link` review now three-plus days old).
- HN query-shape trap recorded: a stray `tags=facetFilters` parameter silently
  zeroes every query; only the `ebpf` control with `exhaustiveNbHits` exposed it.
  The radar checkpoint carries the full method note.
- Community detail is in the radar checkpoint (`community-feedback.md`
  `### 2026-12-26`), not copied here.

## Blocked actions and their exact missing condition

- Zhihu's 23 `排队` rows: needs an operator login (`z_c0`).
- DEV, LinkedIn, X actions beyond the API publish path: needs login; Medium
  additionally needs `MEDIUM_API_KEY` for anything the workflow cannot do.
- Reddit has not been read for five runs: the platform is signed out and its
  cards only serve SSR counters through a plain fetch, so a real reading needs
  the browser with a logged-in session.
- LinkedIn reply to Zhicheng Zhao on `activity-7528503602819149824`: needs the
  operator's authorization.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice the
  same LA day and no other platform is executable.

## Next action

Next LA slot: publish `docs/tutorials/22-android/README.md` to Medium — first
publishable tutorial gap (14 remain). Diff the source against its DEV copy
(`5120170`, public since 2026-11-26) before preparing: if the two differences
are the 2024/2025 DEV editorial class (own H1, dropped blockquote), build from
the source with only the duplicated H1, as today. After any publish, write the
ledger row, mapping, snapshot row, queue section and radar checkpoint in the
same run.
