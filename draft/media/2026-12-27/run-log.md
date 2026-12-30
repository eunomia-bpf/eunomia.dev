# Run log — 2026-12-27

## Mode

Scheduled patrol run, window opened `2026-12-27T00:01:14Z` (= LA 2026-12-26 16:01 PST).
Child skill invoked: `eunomia-social-radar` (one run, window `2026-12-26T00:01Z` →
`2026-12-27T00:35Z`, checkpoint appended to
`.github/publisher/media/community-feedback.md`). Medium ran on the documented
secret-backed `publish-posts` API path, Medium's only login-free channel; no other
publisher was executable today.

## Published

- Medium tutorial 22 —
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-using-ebpf-programs-on-android-45aafc85f19f>
  (story id `45aafc85f19f`, `publishStatus: public`, `publishedAt 1798330240150`
  = `2026-12-27T00:10:40.150Z` = LA 2026-12-26 16:10 PST, spent the LA 12-26
  normal slot). `publish-posts` run `52029623275`, head `448c487a58a`; queue
  cleared by bot commit `6ebf2e13124`. No replies, reposts or other social actions
  taken.

## Prepared artifact

- `draft/media/2026-12-27/22-android/medium-upload.md` (155 lines, 12,716 bytes,
  sha256 `caa0cc25…`) = the DEV artifact
  `draft/media/2026-11-26/22-android/devto.md` (153 lines, 12,656 bytes, sha256
  `c560658b…`) plus one duplicated H1 (`diff` = `2a3,4`). The source
  `docs/tutorials/22-android/README.md` (152 lines, 12,652 bytes, sha256
  `25247e16978a…`) has not changed in this repository since `34eb7423d73`
  (2025-10-06), so it is the same source the DEV copy was built from; the only
  content change against it is DEV's repair of `README.md:44`, the fused list row
  (`README.zh.md:42-43` keeps the two commands separate).
- `draft/media/2026-12-27/22-android/medium.md` — the publisher skill's draft
  record (title, source, tags, canonical relationship, structure baseline,
  duplicate checks, QA state).

## Ledger result

`platforms/medium.json`: +1 `published` row (21), +1 `confirmed_source_urls`
mapping (77), +1 `browser_observations` (24), `last_checked` → 2026-12-27; the file
was verified to round-trip under `json.dumps(indent=2, ensure_ascii=False)` + final
newline before writing. Radar side: `devto.json`/`hackernews.json`/`x.json`/`zhihu.json`/`juejin.json`
+1 observation each, `linkedin.json` +2 (per-post schema), all `last_checked` →
2026-12-27. Summary dates `sources.json`, `published.md` (LF, one new Medium row,
"maps 79 of 128" → 80/128), `not-published.md` (CRLF, new 12-27 paragraph plus the
stale 2026-11-26 claim corrected) and `media/README.md` all → 2026-12-27.
`check_media_ledger.py --show-missing` exit 0; Medium coverage 79/128 → 80/128,
15 English tutorial READMEs still unmapped, next `24-hide`.

Commits: `448c487a58a` (artifact + queue), `6ebf2e13124` (bot, queue cleared),
`da995101513` (ledger + draft record), `54d35693e82` (radar checkpoint + six
platform JSONs).

One ledger correction in the same commit:

- `not-published.md`'s 2026-11-26 paragraph said this source's "Medium copy was
  confirmed earlier". Nothing supports it — `platforms/medium.json` had no
  `android` row, `git log -S 22-android -- platforms/medium.json` is empty, the
  readable snapshot carried only the Chinese Zhihu and Juejin copies plus the DEV
  copy, and the account feed had no such title. That file's own 2026-12-18
  paragraph already warned the sentence was unverified. Corrected the way
  tutorials 13, 14, 19 and 20 were corrected on 12-20/12-21/12-24/12-25.

## Session state

CDP `127.0.0.1:9222` was healthy at window open (`Chrome/146.0.7680.31`), the
12-22/12-25 `runuser` fix held, no repair needed. The default
`omp.browser.headless` daemon is still `failed exit=21`; three probe queries failed
on ecosia/google/mojeek while the radar's two exact-title queries later answered,
which is the partial-flakiness level recorded since 12-23, not a new failure class.
`MEDIUM_API_KEY` and `DEV_TO_API_KEY` are absent locally (`env` match count 0), so
the workflow stays the only Medium and DEV channel. Login matrix (Zhihu `d_c0` but
no `z_c0`, Juejin signed out at `/creator/home`, DEV `/dashboard` →
`magic_links/new`, LinkedIn no `li_at`, X guest cookies only) is in the radar
checkpoint. One browser note: the radar shares these tabs — it navigated
`patrol-medium-dup` mid-QA — so QA tabs are now uniquely named.

## Findings worth acting on

- Post-publish QA passed on both channels with the story minutes old: the feed
  (newest item, `pubDate` second-for-second with the API, 4 `<pre>` byte-equal,
  10 `<h4>`, 0 tables, 0 residual fences, only the `/_/stat` pixel, 1,449 words,
  15 links live) and the visible page (first load held on the Cloudflare
  interstitial, second rendered: exact h1, 4 `pre` with line counts 7/8/20/5,
  self-canonical). The repaired `rm -r /data/local/tmp/assets` row is a separate
  bullet on the public page, which is the visible proof the artifact fix worked.
- The three `[^…]` footnote markers render literally on Medium, as they already do
  on DEV and the canonical page: the English source has no definitions, the
  Chinese one has three, which is why the zh page grows a generated `Footnotes`
  section and the en page does not. Not a platform defect; left as is.
- The Medium clap channel was readable this run (three unchallenged loads):
  tutorial 21 is 0/0 at ~24 h, today's story 0/0 at ~20 min, tutorial 16 unchanged
  at 7 claps/1 response. The December series' reader response is therefore not
  gated — it is flat, which is the honest number.
- DEV has been idle 15 days and flat for a ninth consecutive run (95 articles,
  newest `5244715`) while Medium published 12/13/14/16/17/19/20/21/22. Still an
  operator decision, not a ledger gap.
- New in the window: `maxgio92/xcover-build#6` — a downstream image must add a Rust
  toolchain because "bpftime was rewritten in Rust". First recorded downstream
  build cost of that rewrite; no question attached, so no reply. The live asks stay
  engineering: merge `agentsight#329`, rebase and land `ubpf#844`–`#847` (day five
  past approval). Community detail is in the radar checkpoint
  (`community-feedback.md` `### 2026-12-27`), not copied here.

## Blocked actions and their exact missing condition

- Zhihu's 23 `排队` rows (plus the one `阻塞` row): needs an operator login (`z_c0`).
- DEV, LinkedIn, X actions beyond the API publish path: needs login; Medium
  additionally needs `MEDIUM_API_KEY` for anything the workflow cannot do.
- Reddit has not been read for seven runs: the platform is signed out and its
  cards only serve SSR counters through a plain fetch, so a real reading needs the
  browser with a logged-in session.
- LinkedIn reply to Zhicheng Zhao on `activity-7528503602819149824`: needs the
  operator's authorization.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice the same
  LA day and no other platform is executable.

## Next action

Next LA slot (LA 2026-12-27, from `2026-12-27T08:00Z`): publish
`docs/tutorials/24-hide/README.md` to Medium. `draft/media/2026-11-27/24-hide/devto.md`
is already in the repository, so the upload is that artifact plus a duplicated H1
— after diffing it against the current source to confirm the only differences are
DEV's two repairs (`:368` duplicated sentence, `:384` broken `https: [//github.com/…`
URL). `18-further-reading` is a directory index; `38-btf-uprobe/test-verify` and
`42-xdp-loadbalancer/connect.md` are sub-pages. After any publish, write the ledger
row, mapping, snapshot row, queue section and radar checkpoint in the same run.
