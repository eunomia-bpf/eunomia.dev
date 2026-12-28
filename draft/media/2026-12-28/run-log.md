# Run log — 2026-12-28

## Mode

Scheduled patrol run, window opened `2026-12-28T00:00:37Z` (= LA 2026-12-27 16:00 PST).
Child skills invoked: `eunomia-social-radar` (one run, window `2026-12-27T00:35Z` →
`2026-12-28T01:21Z`, probes `00:18Z`-`01:21Z`), checkpoint appended to
`.github/publisher/media/community-feedback.md`) and `medium-publisher` for the
publication itself. Medium ran on the documented secret-backed `publish-posts` API
path, Medium's only login-free channel; no other publisher was executable today
(only the 23 Zhihu rows are `排队`, and Zhihu is platform-blocked).

## Published

- Medium tutorial 24 —
  <https://medium.com/@yunwei356/ebpf-practical-tutorial-hiding-process-or-file-information-800b4b1882f0>
  (story id `800b4b1882f0`, `publishStatus: public`, `publishedAt 1798416714745`
  = `2026-12-28T00:11:54.745Z` = LA 2026-12-27 16:11 PST, spent the LA 12-27
  normal slot). `publish-posts` run `52193059855`, head `cf48c6cc745`; queue
  cleared by bot commit `dc6252b6d18`. No replies, reposts or other social actions
  taken.

## Prepared artifact

- `draft/media/2026-12-28/24-hide/medium-upload.md` (431 lines, 21,680 bytes,
  sha256 `889d8747…`) = the DEV artifact
  `draft/media/2026-11-27/24-hide/devto.md` (429 lines, 21,617 bytes, sha256
  `97504ac6…`) plus one duplicated H1 (`diff` = `2a3,4`). Against the source
  `docs/tutorials/24-hide/README.md` (431 lines, 21,738 bytes, sha256 `cb926a89…`,
  unchanged in this repository since `34eb7423d73`, 2025-10-06) the upload differs
  only in DEV's two repairs: the `:368` orphan fragment repeating the end of `:366`,
  and the `:384` link written `https: [//github.com/…](https://…)`.
- `draft/media/2026-12-28/24-hide/medium.md` — the publisher skill's draft record
  (title, source, tags, canonical relationship, structure baseline, duplicate
  checks, QA state).

## Ledger result

`platforms/medium.json`: +1 `published` row (22), +1 `confirmed_source_urls`
mapping (78), +1 `browser_observations` (25), `last_checked` → 2026-12-28; the file
was verified to round-trip under `json.dumps(indent=2, ensure_ascii=False)` + final
newline before writing. `sources.json`, `published.md` (LF, one new Medium row,
"maps 80 of 128" → 81/128), `not-published.md` (CRLF, new 12-28 paragraph plus the
2026-11-27 "Medium still has no copy of this source" clause updated to done) and
`media/README.md` summary dates → 2026-12-28. Radar side: seven platform JSONs
appended and `last_checked` → 2026-12-28. `check_media_ledger.py --show-missing`
exit 0; Medium coverage 80/128 → 81/128, 12 publishable English tutorial gaps
remain, next `28-detach`.

Commits: `cf48c6cc745` (artifact + queue), `dc6252b6d18` (bot, queue cleared),
then the ledger commit and the radar commit.

## Session state

CDP `127.0.0.1:9222` was healthy at window open (`Chrome/146.0.7680.31`), the
12-22/12-25 `runuser` fix still holds, no repair needed (fourth consecutive run).
`MEDIUM_API_KEY`/`DEV_TO_API_KEY` are still absent locally, so the workflow stays
the only Medium and DEV channel.

Two operational facts found this run, both recorded in
`.github/publisher/media/README.md`:

- **CDP 9222 exposes exactly one page target.** `/json/list` returns one page
  however many tabs are opened, so `patrol-*`/`radar-*` tab names isolate nothing
  and two lanes using the browser navigate each other's pages. Browser ownership
  must be serialized (or a second profile/port used) when a patrol and the radar
  run together — this, not the site, is why the story page kept being reset.
- **`gh workflow run` can fail loudly while succeeding.** The first dispatch printed
  `Error: failed to parse: value expected` yet had created run `52193059855`; the
  retry created run `52193128754`, which read `No posts in queue to publish` and
  published nothing, so no duplicate story exists. Check `gh run list` before
  re-dispatching.

## Findings worth acting on

- Body QA passed on the official feed (~10 min after publication): newest item,
  `pubDate` second-for-second with the API, 3 tags, 14 `pre` line-for-line equal to
  the 14 artifact fences, 5 `h4` = the source's 4 `##` + 1 `###`, 0 tables, 0
  residual fences, only the `/_/stat` pixel, 4 content URLs 200, and the `:368`
  orphan fragment present 0 times, which is the visible proof the artifact repair
  worked. Method lesson kept in `medium-publisher`: compare `<pre>` blocks by
  stripping markup **before** unescaping entities, otherwise `&lt;bpf/…&gt;` reads
  as a swallowed tag (a false mismatch on the first pass here); Medium's only
  body changes are trimming blank lines at fence edges and the first line's indent.
- The public Medium HTML surface was gated for the whole window: 12 story-page
  loads over ~6 minutes stayed on the Cloudflare interstitial, `/p/<id>`,
  `/@yunwei356` and signed-out `search/posts?q=` were gated, a plain fetch got 403.
  Carried to the next run: the rendered title, `link[rel=canonical]`/`og:url`, and
  the December clap/response baseline (`45aafc85f19f`, `4fcffcea43a9`,
  `ff9bdd9268f3`, `800b4b1882f0`) — now missing for two consecutive runs.
- Login state stands as recorded on 2026-12-27: **X `@yunwei37` is signed out**
  (jar holds `__cuid`/`g_state`/`gt`/`guest_id*`/`personalization_id`, no
  `auth_token`, no `ct0`, `/home` → the signup wall) and medium.com keeps a live
  `connect.sid`; Zhihu (`d_c0`, no `z_c0`), Juejin, DEV (`/dashboard` →
  `magic_links/new`) are signed out. LinkedIn is signed out (no `li_at`,
  `/feed/` → `/login/?session_redirect=…`) and its guest counter channel closed
  today: both tracked post URLs auto-redirect a signed-out visitor to a
  language-selection interstitial and serve a ~740-character shell, so reactions
  and comments are unavailable, not zero (24 and 23 stay the last readable values).
  LinkedIn also needs the operator's authorization for the standing reply. One reading in this run said X was logged in with 2,004 posts;
  the direct jar read is the one kept, and the shared single page target explains
  how a reader can be looking at another agent's page.
- GitHub was read with a stated query, not a bare count:
  `"bpftime" OR "ebpfos" OR "agentsight" OR "actplane" updated:>2026-12-26
  -user:eunomia-bpf` → 14 items, 8 ANOLISA rows, 4 real
  (`maxgio92/ref-radar-data#422`, `layerfs-project#354`/`#358`,
  `jjakimoto/research-issues#243`, `cupola#107`). Two upstream deltas: the alive
  `maxgio92/xcover#269` took a quiet-host rerun comment at `2026-12-27T14:28:42Z`
  (hit path +1.75%, p=0.043, cause stated as unknown) and `maxgio92/xcover-build#6`
  is a pull request merged at `2026-12-27T14:37:07Z`. `updated:>2026-12-27` means
  "≥ that day 00:00Z", which is why window queries use the day-before date.
  Nothing published today carries a question for us, so the radar took no action.
  The standing engineering asks are unchanged: merge `agentsight#329` (six days
  past approval) and rebase and land `ubpf#844`–`#847`. Community detail lives in
  the radar checkpoint (`community-feedback.md` `### 2026-12-28`), not here.
- Two checks closed before the day ended. The Medium feed did catch up: the
  radar's `00:19Z`/`00:30Z` reads saw the previous build (`lastBuildDate
  00:05:12Z`), which predates the `00:11:55Z` publish, and the build at
  `00:21:31Z` lists `800b4b1882f0` as newest — lag, not a syndication failure.
  And the two source defects are still live on the site, as expected: the
  deployed `/tutorials/24-hide/` text carries the `:368` orphan sentence and
  renders `:384` as the literal `https: ` before a link whose visible text is the
  bare `//github.com/...` path, so the repairs exist only in the DEV and Medium
  copies. Fixing them belongs upstream in `bpf-developer-tutorial`, which this
  checkout does not hold.

## Radar provenance

Two radar agents ran in this window. The first (`SocialRadar`) errored on malformed
tool calls and was cancelled mid-flight after a partial report; the second
(`SocialRadar2`) completed the reads and owns `community-feedback.md` and the seven
platform JSON rows. Three of the first agent's claims did not survive the second
agent's direct reads and are corrected above rather than repeated: X "logged in,
2,004 posts" (the jar has no `auth_token`/`ct0`), `eunomia-bpf/agentsight#673` (the
issue does not exist, so its Windows/WSL2 reply-worthy item and the matching
engineering ask are withdrawn), and `maxgio92/xcover-build#6` as an open issue (it
is a merged pull request); `xcover#269` also belongs to the `maxgio92` org, not
`eunomia-bpf`. The first agent's counter readings that no second read contradicted
counter readings were replaced by the second agent's written rows: Juejin
`7692741078310912027` reads 83 阅读 / 评论 0 (not 10), the Zhihu `24-hide` copy was
not read at all (creator center signed out), LinkedIn's counters are unavailable
rather than 0, and Reddit's signed-out cards do expose real comment counts, which
retires the "0 comments is a login limit" note. The checkpoint and the seven JSON
rows are the authority for community numbers, not this log.

## Blocked actions and their exact missing condition

- Zhihu's 23 `排队` rows (plus the one `阻塞` row): needs an operator login (`z_c0`).
- DEV, LinkedIn, and any X action: needs login (X now has one; no X queue row
  exists), Medium additionally needs `MEDIUM_API_KEY` for anything the workflow
  cannot do.
- Reddit needs an operator login for anything we could act on: posting, commenting
  and full deep reply branches. Counting is not one of them — signed-out cards do
  expose real per-post comment counts, which corrects this run's earlier note.
- LinkedIn reply to Zhicheng Zhao on `activity-7528503602819149824`: needs the
  operator's authorization.
- Visible-page QA for `800b4b1882f0`: needs the Medium Cloudflare gate to lift.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice the same
  LA day and no other platform is executable.

## Next action

Next LA slot (LA 2026-12-28, from `2026-12-28T08:00Z`): publish
`docs/tutorials/28-detach/README.md` to Medium.
`draft/media/2026-11-28/28-detach/devto.md` is already in the repository; diff it
against the current source first and classify any difference — a real repair means
building on the DEV artifact (this run), a stale edit trace means drafting from the
source (as for `21-xdp`). In the same run, close the two carried-over Medium checks
once the gate lifts. After any publish, write the ledger row, mapping, snapshot
row, queue section and radar checkpoint in the same run.
