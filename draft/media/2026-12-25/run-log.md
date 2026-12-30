# Run log — 2026-12-25

## Mode

Manual patrol run, window opened `2026-12-25T00:01:03Z` (= LA 2026-12-24 16:01 PST).
Child skill invoked: `eunomia-social-radar` (one run, window
`2026-12-24T00:01Z` → `2026-12-25T00:05Z`, checkpoint appended to
`.github/publisher/media/community-feedback.md`). Medium ran on the documented
secret-backed `publish-posts` API path, Medium's only login-free channel; no other
publisher was executable today.

## Published

- Medium tutorial 20 —
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-20-tc-traffic-control-16af5b79674d>
  (story id `16af5b79674d`, `publishStatus: public`, `publishedAt 1798157423481`
  = `2026-12-25T00:10:23.481Z` = LA 2026-12-24 16:10 PST, spent the LA 12-24
  normal slot). `publish-posts` run `51691708816`, head `33786e99a11`; queue
  cleared by bot commit `d32cf2c3fbb`. No replies, reposts or other social actions
  taken.

## Prepared artifact

- `draft/media/2026-12-25/20-tc/medium-upload.md` (114 lines, 6,289 bytes, sha256
  `03592f17…`) = the source plus one duplicated H1 (`diff` = `3a4,5`). The source
  is byte-identical to `draft/media/2026-11-25/20-tc/devto.md` (sha256
  `89412b38…`), so the Medium and DEV bodies are necessarily the same text and no
  source repair was needed.
- `draft/media/2026-12-25/20-tc/medium.md` — the publisher skill's draft record
  (title, source, tags, canonical relationship, structure baseline, QA state).

## Ledger result

`platforms/medium.json`: +1 `published` row (19), +1 `confirmed_source_urls`
mapping (75), +1 `browser_observations` (21), `last_checked` → 2026-12-25; the
file was verified to round-trip under `json.dumps(indent=2, ensure_ascii=False)` +
final newline before writing. Summary dates `sources.json`, `published.md` (LF,
one new Medium row), `not-published.md` (CRLF, new 12-25 paragraph) and
`media/README.md` all → 2026-12-25. `check_media_ledger.py` exit 0; Medium
coverage 77/128 → 78/128, 15 publishable tutorial gaps left, next `21-xdp`.

Two stale snapshot statements corrected in the same commit:

- `published.md` said the machine ledger "maps 68 of 127 English source files
  (2026-11-03)"; the real figure is 78 of 128 as of this run.
- `not-published.md:143` claimed tutorial 20's "Medium copy was confirmed in
  2023". Four channels contradict it: `platforms/medium.json` has zero
  occurrences of `20-tc`/`traffic control`/`224e`, `git log -S 20-tc` on that file
  is empty, no repository file carries a tutorial-20 Medium URL, and the account
  feed back to 2026-11-03 lists no such title — while neighbouring tutorials
  19/23/25/26/27/34 do have 2023-era Medium rows, so a real historical copy would
  have been recorded. Same unsupported-"2023" class already corrected for
  tutorials 13, 14 and 19.

## Session state

CDP `127.0.0.1:9222` was down at window open (`curl` rc=7; supervisor only
reached `waiting for config /var/run/gem/browser-supervisor.json`) — the image
defect recurred for the tenth time in a fresh container, missing
`/usr/local/bin/runuser`. `sudo -n ln -sfn /usr/sbin/runuser
/usr/local/bin/runuser` fixed it; supervisor logged `2026-12-25 08:01:41 …
Chromium ready on 127.0.0.1:9222, pid=43457` (`Chrome/146.0.7680.31`). Login
matrix and the rest of the platform state are in the radar checkpoint; `MEDIUM_API_KEY`
and `DEV_TO_API_KEY` are absent locally (`env` match count 0), so the workflow stays
the only Medium and DEV channel.

## Findings worth acting on

- `web_search` was fully degraded this run — all five providers failed on two
  attempts (startpage "no renderable content", duckduckgo bot challenge,
  ecosia/google/mojeek `Shared browser daemon unavailable`, the last three because
  the shared browser daemon was down with CDP), worse than 12-24's 1-of-3. Bing
  additionally ignored quoting on every channel tried, so the duplicate question
  was answered by Medium's own surfaces instead.
- The clap/response baseline blocked for eight runs is readable signed-out — the
  blocker was the reading rule, not the interstitial. The story action bar and the
  author profile list both expose the counters: tutorial 16 `ff9bdd9268f3` = 7 claps
  / 1 response (a praise reply from Asiagijoseph, no question), SchedCP
  `0f0a7e11dd73` = 1 clap / 0, and tutorials 11/12/13/14/17/19 plus the Lean and GPU
  posts render no counter, which means zero (SchedCP shows the clap counter and omits
  the response one, so a zero is omitted rather than hidden). Recorded as a
  `browser_observations` item in `medium.json`; this baseline needs no login.
- Every platform is signed out in the shared browser — Zhihu (`/creator` → `/signin`,
  no `z_c0`), Juejin (`/creator/home` → `juejin.cn/`), Xiaohongshu (`/explore` →
  `rednote.com` login wall), DEV (`/dashboard` → `/dev.to/magic_links/new`, empty
  jar), X as guest, LinkedIn (`/feed/` → `/login/`, no `li_at`). Medium's own surfaces
  settled the duplicate question the search engines could not: `/search/posts?q=` for
  the exact title returns only `16af5b79674d`, and the public profile list (80 posts,
  2023-02-17 → today) holds no other tc / Traffic Control story — so
  `not-published.md:143`'s "confirmed in 2023" is dead, not merely unsupported.
- The live asks today are engineering, not social: merge `eunomia-bpf/agentsight#329`
  (the `sslsniff` teardown fix), answer `iovisor/ubpf#846` and rebase all four `ubpf`
  PRs (three days past approval, all `mergeable_state: behind`), and own the bpftime
  `epoll_wait` batching plus the new `/proc/self/maps` first-hit cost measured by
  `xcover#269`. The radar took no social action.
- The two-agent CDP read hazard from 2026-12-24 recurred immediately: the first
  ungated page read returned another tab's document (eunomia.dev's tutorial-19
  page) instead of the story. Every reading after that was gated on
  `location.href` containing the expected story id.
- The Medium story page was behind the Cloudflare interstitial on the first load
  and rendered completely on the second; the feed needed ~10 minutes to carry the
  story. Neither is a defect, but both set the QA order: feed diff first, browser
  render second, with retries.
- Community detail is in the radar checkpoint (`community-feedback.md`
  `### 2026-12-25`), not copied here.

## Blocked actions and their exact missing condition

- Zhihu's 23 `排队` rows: needs an operator login (`z_c0`).
- DEV, LinkedIn, X actions beyond the API publish path: needs login; Medium
  additionally needs `MEDIUM_API_KEY` for anything the workflow cannot do.
- Reddit has not been read for four runs: the platform is signed out and its cards
  only serve SSR counters through a plain fetch, so a real reading needs the browser
  with a logged-in session.
- LinkedIn reply to Zhicheng Zhao on `activity-7528503602819149824`: needs the
  operator's authorization.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice the
  same LA day and no other platform is executable.

## Next action

Next LA slot: publish `docs/tutorials/21-xdp/README.md` to Medium — first
publishable tutorial gap (15 remain). Diff the source against its existing DEV
artifact before preparing, so the Medium upload needs only the duplicated H1 if
nothing changed. After any publish, write the ledger row, mapping, snapshot row,
queue section and radar checkpoint in the same run.
