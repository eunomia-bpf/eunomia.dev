# Run log — 2026-12-21

## Mode

Manual patrol: the user invoked `eunomia-content-patrol` to execute the run end to end, so
`排队` authority applies to authorized work. Window opened `2026-12-21T00:00:51Z`
= LA 2026-12-20 16:00 PST, and no publication had happened on LA 12-20, so the normal slot was
available. Children invoked: `eunomia-social-radar` (subagent `SocialRadar`, 50m39s, which wrote
only the `### 2026-12-21` checkpoint in `.github/publisher/media/community-feedback.md`) and
`medium-publisher` (the Medium publication), with the `publish-posts` secret-backed workflow as the
Medium channel. Ledger JSON writes stayed with the parent so no file was edited concurrently.

## Published

- `docs/tutorials/14-tcpstates/README.md` → Medium
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-14-recording-tcp-connection-status-and-tcp-rtt-d9d3e3f9315f>
  (story `d9d3e3f9315f`, `publishStatus: public`, `2026-12-21T00:11:05.888Z` = LA 2026-12-20
  16:11 PST, **uses the LA 12-20 normal slot**; tags `ebpf`/`linux`/`tutorial`; `canonicalUrl`
  empty, page self-canonicalizes). `publish-posts` run `50698692371` (`platforms=medium`,
  `publish_count=1`, `draft_only=false`) succeeded `00:07:04Z`→`00:11:11Z`; queue emptied by bot
  commit `af819081363`, local `main` fast-forwarded, no `(fetch first)` rejection. Full record:
  `draft/media/2026-12-21/14-tcpstates/medium.md`.

## Prepared artifact

- `draft/media/2026-12-21/14-tcpstates/medium-upload.md` (414 lines / 22,009 bytes, sha256
  `e408e733291335a51a0bc53eb66c3c872b2f6c3d431c9bdfc9788fac3f0ac685`) — **`draft/media/2026-11-21/14-tcpstates/devto.md`
  plus one edit**: `diff` is exactly `2a3,4`, the duplicated H1 Medium needs (the publisher strips
  the first H1 into the API `title`, and Medium never renders that field in the body). Against the
  source (410 lines / 21,937 bytes, sha256 `efc6e60593d34df6680d68dbab6e1e5aa122be9d462d2b31416169cbdf542e9d`)
  the diff is 22 lines = that H1 plus the six repairs DEV `4ggl` already made, so the Medium and DEV
  copies of tutorial 14 are guaranteed identical. Deriving the artifact from the DEV copy rather
  than re-repairing the source is what makes that guarantee mechanical.

## QA

- **Channel choice:** the story page hit the Cloudflare interstitial on three visible-browser loads
  (Rays `a6d2b4baf9ae4809`, `a6d2b53adee24809`, `a6d2b5be0db64809`) **and** a plain fetch answered
  403 `Attention Required!`, so 2026-12-20's "plain fetch serves full SSR" observation did not
  repeat and the official RSS feed carried the body QA. Consequence: `d9d3e3f9315f` has no
  clap/response baseline, same as `aac2a935ed41` and `97ea55cf7fed`.
- **Feed** (`medium.com/feed/@yunwei356`, `lastBuildDate Mon, 21 Dec 2026 00:20:48 GMT`): newest
  item, exact title, `pubDate Mon, 21 Dec 2026 00:11:05 GMT` equal to the API timestamp to the
  second, three tags, **9 `<pre>` equal to the artifact's 9 fences after `<br>`→whitespace plus
  whitespace collapsing (0 mismatches)**, 9 `<h4>` for the source's 5 `##` + 4 `###`, 0 tables,
  0 leaked fences, single `<img>` = the `medium.com/_/stat` pixel, 2,680 words, 7 distinct outbound
  links all HTTP 200. Method note kept: newline-only normalization yields 6 false mismatches on
  this pair, and a "0 pairs" count means an empty fence list, not a pass.
- **Canonical pages:** `/tutorials/14-tcpstates/` and `/zh/tutorials/14-tcpstates/` both 200 +
  self-canonical with correct en/zh H1s. The English canonical page still renders all six source
  defects the platform copies repair — recorded, not fixed (the site source is not a patrol edit).
- **Duplicate checks before publishing** were clean on all three channels: no `medium.json` row,
  `published.md` exact-title hit only in the DEV row, account feed's 10 items without the title.

## Session state (all signed out; visible Chrome via `app: { cdp_url: "http://127.0.0.1:9222" }`)

Medium `/me/stories` → Cloudflare; Zhihu `/creator` → `/signin?next=%2Fcreator` (no `z_c0`, so the
23 `排队` rows stay platform-`阻塞`); Juejin `/creator/home` → `juejin.cn/`; DEV `/dashboard` →
`/dev.to/magic_links/new`; LinkedIn `/feed` → `/login?session_redirect=…`; X guest.
`MEDIUM_API_KEY` and `DEV_TO_API_KEY` are absent locally, so the workflow stays the only Medium
channel. CDP 9222 healthy, 16th consecutive check, `Chrome/146.0.7680.31`; the default
`omp.browser.headless` daemon is still `failed exit=21`.

## Ledger result

`medium.json` 14 → 15 `published` rows, `confirmed_source_urls` 70 → 71, `browser_observations`
17 → 18, `pending_verification` item 3 extended, daily.dev Lean row gained its first impressions
reading; `devto.json`, `hackernews.json`, `x.json` (2 rows), `linkedin.json` (2 rows) gained
2026-12-21 observations; `lobsters.json` only its date moved (nothing changed); `reddit.json` was
not re-probed (known 403) so its date stayed put. Summary dates `sources.json`, `published.md`
(LF), `not-published.md` (CRLF preserved), `media/README.md:3` → 2026-12-21. Medium coverage
**73 → 74/128** (86 confirmed); DEV unchanged at 88/128.
`python3 .github/publisher/media/check_media_ledger.py` exits 0.

- **HN method correction.** `hn.algolia.com` ANDs the values inside `tags`, so `tags=story,comment`
  returns `nbHits 0` for every query — `query=ebpf` with it is 0 with no date filter at all. Every
  zero taken with that parameter, including 2026-12-20's "proof", was an artifact. With
  `facetFilters=[["story","comment"]]` today's zero is real: six tracked terms 0, and the 3
  `bpftime` + 8 `actplane` hits are all text false positives. Recorded in `hackernews.json` and in
  `community-feedback.md` § Open Items.
- **Two ledger-snapshot corrections** of the known class: `not-published.md` claimed tutorial 14's
  "Medium copy has been confirmed since 2023" (no ledger row anywhere); corrected to record this
  run's publication. While fixing it, the same string matched the `19-lsm-connect` paragraph first,
  which was reverted — the pattern `copy has been confirmed since 2023. The artifact repairs …`
  recurs across paragraphs, so a blind `replace(...,1)` lands on the wrong one; anchor on the
  paragraph's own defect count.
- **GitHub code search works with the authenticated `gh` token**, retiring 2026-12-20's "401
  unauthenticated" note; first citation snapshot is in the checkpoint (`qmonnet/awesome-ebpf`,
  `isovalent/eCHO` ep130, `NixOS/nixpkgs` `ecc` homepage, `MrWQ/vulnerability-paper`).
  `jedipunkz/jedipunkz.github.io#100` (a Japanese eBPF writer's public idea list citing ActPlane and
  AgentSight) is recorded as a watch item, first seen here although it predates the window.
- **Medium's RSS is a 10-item window that now evicts**: `01f2a8c5fb49` (2026-08-24) left it when
  tutorial 14 entered, so the feed is no longer evidence that an older story is public.
- Nothing in the window needed a reply; the two standing candidates (LinkedIn
  `activity-7528503602819149824`, the bpftime batching item from `xcover#266`) stay gated on
  publishing authority.

## Blockers

None blocked the run. Everything gated is login-gated and unchanged: 23 Zhihu `排队` rows, Juejin
and Xiaohongshu content surfaces, Medium editor-side items, Medium claps/responses, LinkedIn
impressions and full threads, daily.dev comment counts, Reddit `search.json` (403).
`web_search` was not exercised, so repost/copy detection for tutorials 12–14 stays unattempted,
not negative.

## Next action

1. Next patrol: if the LA-day slot is open, publish `docs/tutorials/16-memleak/README.md` to Medium
   (19 candidate tutorial gaps remain). Inspect its DEV copy / `confirmed_source_urls` state first
   to derive the needed source repairs, then duplicate the H1 — the same two-line-derivation route
   used today.
2. Take the clap/response baseline for `d9d3e3f9315f`, `aac2a935ed41`, `97ea55cf7fed` once a login
   or an unchallenged client path exists; re-run the seven HN terms with `facetFilters`.
3. Watch whether `publish-posts.yml` emits a schedule event on 2026-12-22 (cron `00 7 * * 2`).
4. Zhihu resumes at `docs/blog/posts/agentcgroup-characterization.zh.md` after a login.
