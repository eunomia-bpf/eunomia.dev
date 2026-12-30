# Run log — 2026-12-22

## Mode

Manual patrol: the user invoked `eunomia-content-patrol` to execute the run end to end, so
`排队` authority applies to authorized work. Window opened `2026-12-22T00:01Z` = LA
2026-12-21 16:01 PST, and nothing had been published on LA 12-21, so the normal slot was
available. Children invoked: `eunomia-social-radar` (subagent `SocialRadar`, 29m23s, which
edited only the `### 2026-12-22` checkpoint plus two `## Open Items` rows in
`.github/publisher/media/community-feedback.md`) and `medium-publisher` (the Medium
publication), with the `publish-posts` secret-backed workflow as the Medium channel. All
`platforms/*.json`, snapshot, queue and run-log writes stayed with the parent, so no file was
edited concurrently.

## Execution exception (the reason this run-log exists)

- **The browser stack was dead at window open and was repaired in-run.** `http://127.0.0.1:9222`
  refused connections (`curl` exit 7) and the supervisor log stopped at
  `waiting for config /var/run/gem/browser-supervisor.json`. Root cause is the same image defect
  documented nine times before: the image has no `/usr/local/bin/runuser`, so the supervisor
  script cannot drop privileges and Chromium never starts. Fix, no reboot:
  `sudo -n ln -sfn /usr/sbin/runuser /usr/local/bin/runuser`; the supervisor then logged
  `2026-12-22 08:01:48 … Chromium ready on 127.0.0.1:9222, pid=10720` (`Chrome/146.0.7680.31`).
  Consequence for the record: 2026-12-21's "16 consecutive checks needed no repair" streak ends,
  and every `browser.open` in this Workspace still has to pass `app: { cdp_url:
  "http://127.0.0.1:9222" }` because the default `omp.browser.headless` daemon remains
  `failed exit=21`.

## Published

- `docs/tutorials/16-memleak/README.md` → Medium
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-16-monitoring-memory-leaks-ff9bdd9268f3>
  (story `ff9bdd9268f3`, `publishStatus: public`, `2026-12-22T00:11:29.867Z` = LA 2026-12-21
  16:11 PST, **uses the LA 12-21 normal slot**; tags `ebpf`/`linux`/`tutorial`; `canonicalUrl`
  empty and both `link[rel=canonical]` and `og:url` equal the story URL). `publish-posts` run
  `50932480778` (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `397f4c93b0c`)
  succeeded, job ~19 s; queue emptied by bot commit `0cfd2a92618`, local `main` fast-forwarded,
  no `(fetch first)` rejection. Full record: `draft/media/2026-12-22/16-memleak/medium.md`.
- The queue-commit push (commit `397f4c93b0c`, no `[skip ci]` in its message) did trigger
  `Deploy Static Pages` run `50932466536` → `success`, which re-confirms the Deploy-trigger
  gotcha in `.github/publisher/media/README.md`: GitHub matches `[skip ci]` anywhere in the
  message and suppresses the whole push, so `app/out` would not have rebuilt.
- `publish-posts.yml` cron is `00 7 * * 2` (the file comment saying "Mondays at 4:30 AM UTC" is
  stale). Historical `schedule` runs landed at `2026-12-16T02:42:44Z`, `2026-12-08T19:11:47Z`,
  `2026-12-02T03:46:48Z` — never at 07:00 UTC, and there was none on Tuesday 2026-12-15. Today's
  07:00 UTC event falls after this window and, with `posts_queue.txt` at 0 bytes, is expected to
  be a no-op; the next run confirms it.

## Prepared artifact

- `draft/media/2026-12-22/16-memleak/medium-upload.md` (486 lines / 32,216 bytes, sha256
  `d220a85d532fcf38ae0e9cd06c5d9b00c9d9914ee42ec19f411d86332e3d6757`) — **the source plus three
  edits**, `diff` = `2a3,4` (the duplicated H1 Medium needs) plus two paragraph splits at source
  `:45` (`…but not deallocated.For commonly used…`) and `:297` (`…statistics data for memory
  allocations.First, the…`). Against the source (480 lines / 32,156 bytes, sha256
  `92ed7af0e21220cbe59fd6433bbfd360d503c99a50dbec452915a23a995937aa`) that is the entire delta.
- Why the splits are legitimate: `README.zh.md` has both as separate paragraphs (`:45/:47`,
  `:298/:300`), and both render glued on the live canonical page (each string found twice in the
  fetched HTML before publishing). Unlike tutorials 13/14 there was **no DEV repair set to
  derive from**: DEV `1j3b` (article 1736317, body 30,547 bytes vs the source's 32,156) carries
  both fusions and predates three later source additions (the `> The complete source code:` line,
  the blazesym v0.2.0 sentence, the whole `## Testing memleak` section). So the Medium copy is the
  first English copy of tutorial 16 with these repairs, and it is now ahead of DEV.

## QA

- **Channel choice, inverted from the last two runs:** the story page rendered fully in the
  visible browser on three loads (12–14 s waits, no interstitial), while a plain fetch of the same
  URL returned 403 `Attention Required!`. On 2026-12-20 the browser was challenged and the fetch
  served full SSR; on 2026-12-21 both were blocked. Conclusion recorded in `medium.json`: the
  interstitial is per-path and per-session, never evidence that a story is unavailable. Both
  channels were used anyway.
- **DOM:** `document.title` `eBPF Tutorial by Example 16: Monitoring Memory Leaks | by yunwei37 |
  Dec, 2026 | Medium`, `h1` exact, 13 `pre` (the artifact's 13 fences), 10 headings for the
  source's 8 `##` + 2 `###`, 0 tables, only `img` is the 32 px author avatar, 4,390 words / 75
  paragraphs in `article`, 0 remaining `[a-z][.!?][A-Z]` fusions, and both repaired boundaries
  render as separate `<p>`.
- **Feed** (`medium.com/feed/@yunwei356`, `lastBuildDate Tue, 22 Dec 2026 00:13:44 GMT`): newest
  item, exact title, `pubDate Tue, 22 Dec 2026 00:11:29 GMT` equal to the API timestamp to the
  second, three tags, **13 `<pre>` equal to the artifact's 13 fences after `<br>`→newline plus
  whitespace collapsing, 0 mismatches**, 10 `<h4>`, 0 tables, 0 leaked fences, single `<img>` =
  the `medium.com/_/stat` pixel, 6 distinct outbound links all HTTP 200. Feed lag was ~2 minutes
  this run (the story was already newest at the first poll), versus ~10 minutes on 2026-12-21.
  Window eviction continues: `59aff1cc69a5` (2026-10-17) is now the oldest item the feed evidences.
- **Clap/response baseline — root cause found, not another client path.** On an unchallenged
  signed-out story page `[data-testid=clapButton]` does not exist, the `aria-label="responses"`
  link renders empty, and no numeric element is present. So `ff9bdd9268f3`, `d9d3e3f9315f`,
  `aac2a935ed41` and `97ea55cf7fed` have no baseline because the number is not in the signed-out
  DOM at all; the missing condition is a **logged-in Medium session** (or `MEDIUM_API_KEY`, which
  is absent locally).
- **Canonical pages:** `/tutorials/16-memleak/` and `/zh/tutorials/16-memleak/` both 200 +
  self-canonical; the English page's structure equals the source baseline (1 H1 / 8 H2 / 2 H3 /
  13 `pre`, 0 tables, 0 content images, 0 Mermaid) and still renders both fused sentences.
  `docs/tutorials/**` syncs from `eunomia-bpf/bpf-developer-tutorial`, which is not checked out
  here, so the fix belongs upstream — recorded, not fixed.
- **Duplicate checks before publishing** were clean on all three channels (no `medium.json` row
  and no mapping, `published.md` hit only the Chinese Zhihu/Juejin rows, feed's 10 items without
  the title). No stale "confirmed since 2023" claim exists for tutorial 16, so that correction
  class did not recur.

## Session state (all signed out; visible Chrome via `app: { cdp_url: "http://127.0.0.1:9222" }`)

Medium `/me/stories` → Cloudflare `Just a moment...`; Zhihu `/creator` →
`/signin?next=%2Fcreator` (cookie set lacks `z_c0`, so the 23 Zhihu `排队` rows stay
platform-`阻塞`); Juejin `/creator/home` → `juejin.cn/`; DEV `/dashboard` →
`/dev.to/magic_links/new`; LinkedIn `/feed` → `/login/?session_redirect=…`; X guest.
`MEDIUM_API_KEY` and `DEV_TO_API_KEY` are absent locally, so the workflow stays the only Medium
channel. Open-row census across the whole queue: 24 unchecked rows = 23 Zhihu `排队` + 1 Zhihu
`阻塞` (`53-egress-pacer`); **no other platform has an open row**, which is why Medium was the
only executable publication.

## Ledger result

`medium.json` 15 → 16 `published` rows, `confirmed_source_urls` 71 → 72, `browser_observations`
18 → 19, `pending_verification` item 3 extended; `devto.json`, `hackernews.json`, `x.json`
(2 rows), `linkedin.json` (2 rows) gained 2026-12-22 observations and `lobsters.json` only its
date; `reddit.json` was not re-probed (known 403) so its date stayed at 2026-12-20. Summary dates
`sources.json`, `published.md` (LF), `not-published.md` (CRLF preserved), `media/README.md:3` →
2026-12-22. Medium coverage **74 → 75/128** (88 confirmed entries = 16 rows + 72 mappings); DEV
unchanged at 88/128. Every JSON was round-trip-checked (`json.dumps(indent=2)` + trailing newline
reproduces the file byte-for-byte) before writing. `python3
.github/publisher/media/check_media_ledger.py` exits 0 with 0 ERROR lines.

## Findings worth the parent's attention

- **OSUOSL approved bpftime hosting.** `osuosl/website#128` merged `2026-12-21T22:29:22Z`: one
  aarch64 VM, added to `aarch64.yml` and `hosted.yml`. Next check is whether the live
  aarch64/hosted project pages render it. This is the run's most consequential external event.
- **Copy detection found a real canonical problem.** `spot.bingo` republishes tutorial 14 verbatim,
  self-canonical, credited as `Source: Dev.to`, linking only DEV `4ggl` and never eunomia.dev —
  third-party copies ride the syndication and credit the mirror, not the canonical domain.
  Suggested (not done): link the canonical eunomia.dev page from DEV bodies. `tsecurity.de`'s
  tutorial-14 URL now 301s to a generic shell (false positive); `sso.palaestinaonline.de` 403
  (uninspectable). Tutorials 12/13 show no third-party copy; tutorial 16 only our own DEV copy,
  repo forks, and an unrelated 2024 LinkedIn post.
- **`honeybee-studio/honeybeepf-llm#511`**: a third-party benchmark discarded all twelve runs
  because AgentSight's `sslsniff` kept 1 of 4 vCPUs busy for 5 hours after teardown. Added to
  `## Open Items` as an upstream cleanup item for us to own; no public reply is due.
- **HN is genuinely quiet, and the reason is now mechanical.** With `facetFilters=[["story","comment"]]`
  the eight tracked terms returned 31 hits, all false positives; `actplane`'s 18 are Algolia typo
  tolerance matching `Airplane`. `control_ebpf` is 0 under `tags=story` and `tags=comment`
  separately, so 2026-12-21 really was a quiet Sunday. The 12-21 Open Items ask (a method note in
  `hackernews.json`) was verified present and that row is closed.
- Flat everywhere else: DEV 95 articles unchanged, `5244715`/`5182707` 0 reactions / 0 comments;
  X Lean views 2060 → 2061 with interactions unchanged, GPU post byte-identical; LinkedIn Akeep 24
  / Lean 23 unchanged (a `5 Comments` label appeared on one guest load and did not reproduce, so
  `visible_comments` stays null); Lobsters `eunomia`/`bpftime` 2 results each — ours or from 2023;
  daily.dev cards flat (3 and 2 impressions, 0 comments); ANOLISA 703 → 704 stars, `pushed_at
  2026-12-21T17:43:22Z`, `src/agentsight/README.md:612` still the only attribution line;
  `iovisor/ubpf#844`–`#847` open with 0 human comments for a third day. Recurring false positive:
  `chrono-meta/forge-harness#102`, third run in a row.

## Blockers

Nothing blocked the run beyond the browser repair above. Everything gated is login-gated and
unchanged: 23 Zhihu `排队` rows (missing condition: a Zhihu session cookie `z_c0`), Juejin and
Xiaohongshu content surfaces (their session cookies), Medium editor-side items and
claps/responses (a logged-in Medium session or `MEDIUM_API_KEY`), LinkedIn impressions and full
comment threads, daily.dev comment counts, Reddit `search.json` (403). `web_search` worked, so
copy detection is a real result, not a degradation.

## Next action

1. Next patrol: if the LA-day slot is open, publish `docs/tutorials/17-biopattern/README.md` to
   Medium (18 candidate tutorial gaps remain). It has a DEV copy (`11e7`, 2026-11-23) and a
   prepared artifact `draft/media/2026-11-23/17-biopattern/devto.md`; diff that copy against the
   334-line source first, like tutorials 13/14, then duplicate the H1.
2. Confirm whether `publish-posts.yml` emitted its 07:00 UTC Tuesday schedule event today and that
   it was a no-op on the empty queue.
3. Verify the live OSUOSL aarch64/hosted project pages now list bpftime (`osuosl/website#128`).
4. Take the Medium clap/response baseline through a logged-in path only; re-check
   `ff9bdd9268f3` for its first echo, and `iovisor/ubpf#844`–`#847` on review day 4.
5. Zhihu resumes at `docs/blog/posts/agentcgroup-characterization.zh.md` after a login. LinkedIn
   `activity-7528503602819149824` and the bpftime batching ask from `xcover#266` stay gated on
   publishing authority.
