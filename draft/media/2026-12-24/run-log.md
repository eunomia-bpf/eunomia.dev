# Run log — 2026-12-24

## Mode

Manual patrol run, window opened `2026-12-24T00:01:24Z` (= LA 2026-12-23 16:01 PST).
Child skill invoked: `eunomia-social-radar` (one run, two-day window, checkpoint
appended to `.github/publisher/media/community-feedback.md`). Medium work ran on
the documented secret-backed `publish-posts` API path, which is Medium's only
login-free channel; no other publisher was executable today.

## Execution exception (the reason this run-log exists)

The 2026-12-23 patrol published Medium tutorial 17 and recorded nothing at all:
no `platforms/medium.json` row, no `confirmed_source_urls` mapping, no queue
section, no `published.md` row, no `run-log.md`, and no social-radar checkpoint.
Consequence observed at 00:01Z today: `check_media_ledger.py --show-missing
--platform medium` still listed `docs/tutorials/17-biopattern/README.md` as the
first missing tutorial, i.e. a published item presented as a gap. `check_media_ledger.py`
catches ledger/snapshot drift; it cannot catch a publication that was never
entered, so this class is only caught by recording the publish in the same run.

Reconciled today from two channels (details in the 2026-12-24 queue section):
official feed `medium.com/feed/@yunwei356` (`pubDate Wed, 23 Dec 2026 00:11:42 GMT`,
second-for-second with bot commit `443e635a902`; 11 `<pre>` byte-identical to the
11 fences of the upload; 5 `<h4>` = source 4 `##` + 1 `###`; 0 tables; only the
stat pixel image) and the visible signed-out page (exact `document.title` and
`h1`, 11 `pre`, 0 backtick characters in the body, the duplicated compatibility
sentence absent while the original lowercase clause stays once,
`} counters SEC(".maps");` intact inside its code block, `(filter_dev is true)`
clean, `link[rel=canonical]` and `og:url` self-referential).

## Published

- Medium tutorial 19 — <https://medium.com/@yunwei356/ebpf-tutorial-by-example-19-security-detection-and-defense-using-lsm-7010592f5b40>
  (story id `7010592f5b40`, `publishStatus: public`, `publishedAt 1798071220527`
  = `2026-12-24T00:13:40.527Z` = LA 2026-12-23 16:13 PST, spent the LA 12-23
  normal slot). `publish-posts` run `51470893082`, head `205acf516f8`; queue
  cleared by bot commit `944b0efccc3`; own push also triggered `Deploy Static
  Pages` run `51470879745` (success). No replies, reposts or other social actions
  taken.
- Recorded retroactively: Medium tutorial 17 —
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-17-count-random-sequential-disk-i-o-11f3ad3dbda6>
  (story id `11f3ad3dbda6`, run `51205479517`, spent the LA 12-22 normal slot).

## Prepared artifact

- `draft/media/2026-12-24/19-lsm-connect/medium-upload.md` (174 lines, 8,147
  bytes, sha256 `7ebd7b7a…`) = `draft/media/2026-11-24/19-lsm-connect/devto.md`
  plus one duplicated H1 (`diff` = `2a3,4`), so it carries DEV `321l`'s single
  repair of `README.md:154` and the two English copies now match. No new file
  `medium.md` this run: the queue section and the ledger rows hold the record.

## Session state

CDP `127.0.0.1:9222` healthy at window open (`Chrome/146.0.7680.31`); the 2026-12-22
`runuser` symlink held, no repair needed. Signed out everywhere that matters:
Zhihu (no `z_c0`), Juejin, DEV (empty jar), LinkedIn (no `li_at`), X (guest),
Medium `/me/stories` behind the Cloudflare interstitial. `MEDIUM_API_KEY` and
`DEV_TO_API_KEY` are absent locally, so the workflow stays the only Medium and
DEV channel. Method note: with two agents driving one CDP browser a page read can
return another tab's document, so every reading is now gated on an assertion that
`location.href` contains the expected story id.

## Ledger result

`platforms/medium.json`: +2 `published` rows (18), +2 `confirmed_source_urls`
mappings (74), +1 `browser_observations` (20), `pending_verification` item 3
extended, `last_checked` → 2026-12-24. Radar bumped
`devto/hackernews/x/linkedin.json` to 2026-12-24 with real readings;
`lobsters/reddit/zhihu/juejin/xiaohongshu.json` unchanged (no new reading).
Summary dates `sources.json`, `published.md` (LF, two new Medium rows),
`not-published.md` (CRLF, 2026-12-24 + back-filled 2026-12-23 paragraphs) and
`media/README.md` all → 2026-12-24. `check_media_ledger.py` exit 0; Medium
coverage 75/128 → 77/128. Two unsupported snapshot claims corrected in
`not-published.md` (tutorial 19 "confirmed since 2023"; tutorial 17 "the Medium
copy is the 2026-12-18 publication below" — that day published `11-bootstrap`).

## Findings worth acting on

Full checkpoint is in `community-feedback.md`; not copied here. The two that
matter: `iovisor/ubpf#846` came back CHANGES_REQUESTED with an ASan repro
(extend the relocation guard to `sh_link`; `relo_symtab_idx` narrowing to `int`
lets the `>= section_count` test miss negatives) with `#844`/`#845`/`#847`
approved and none merged — engineering work, not a patrol action; and the
AgentSight `sslsniff` child-process teardown has a second independent report
(`datrail/railmon#245`), with `railmon#183` merged for the 1.0.36 SSE
`response_chunk` shape, both now Open Items. Also corrected: the `publish-posts`
`schedule` event did fire on a Tuesday but at `2026-12-22T14:42:32Z`, not the
declared `07:00Z`, against an empty queue (no-op).

## Blocked actions and their exact missing condition

- Zhihu's 23 `排队` rows: needs an operator login (`z_c0`).
- DEV, Medium, LinkedIn, X actions beyond the API publish path: needs login;
  Medium additionally needs `MEDIUM_API_KEY` for anything the workflow cannot do.
- Medium clap/response baselines (seven runs): needs a signed-in or unchallenged
  reader path; both were challenged again today.
- LinkedIn reply to Zhicheng Zhao on `activity-7528503602819149824`: needs the
  operator's authorization.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice the
  same LA day and no other platform is executable.

## Next action

Next LA slot: publish `docs/tutorials/20-tc/README.md` to Medium — the DEV
artifact `draft/media/2026-11-25/20-tc/devto.md` was a byte-identical copy of the
source, so the Medium upload needs only the duplicated H1 after a `diff`
re-check. After any publish, write the ledger row, mapping, snapshot row, queue
section and radar checkpoint in the same run.
