# Run log — 2026-12-20

## Mode

Manual patrol: the user invoked `eunomia-content-patrol` to execute the run end to end, so
`排队` authority applies to authorized work. Window opened `2026-12-20T00:01Z`
= LA 2026-12-19 16:01 PST. Children invoked: `eunomia-social-radar` (via two scout subagents,
`SiteCheck` and `EchoSearch`) and `medium-publisher` (the Medium publication), with the
`publish-posts` secret-backed workflow as the Medium channel.

## Published

- `docs/tutorials/13-tcpconnlat/README.md` → Medium
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-13-statistics-of-tcp-connection-delay-with-libbpf-aac2a935ed41>
  (story `aac2a935ed41`, `publishStatus: public`, `2026-12-20T00:11:37.823Z` = LA 2026-12-19
  16:11 PST, **uses the LA 12-19 normal slot**; tags `ebpf`/`tutorial`/`linux`; `canonicalUrl`
  empty, page self-canonicalizes). `publish-posts` run `50557861924` (`platforms=medium`,
  `publish_count=1`, `draft_only=false`, head `f972db3744b`) succeeded; queue emptied by bot
  commit `14c03d781bb`, no `(fetch first)` rejection.

## Prepared artifacts

- `draft/media/2026-12-20/13-tcpconnlat/medium-upload.md` (576 lines / 24,804 bytes, sha256
  `10551d9268a06adf3cb64ac00117ce293a700b19aa079f0b35e15e1b4fb527c3`) — the source (573 lines /
  24,661 bytes, sha256 `707eec7f5819cbc505320b2f0994a4bd4dae51aeaa590e9e03439ce3747ecef9`) plus
  the duplicated H1 and the same four repairs the DEV copy `45kc` applied, so both syndications
  of tutorial 13 now carry the same body: relative `tcpconnlat1.png` → the `_content-assets`
  URL, `/*".` → `/**` (line 209), the fused `BPF … .bpf.o".GEN-SKEL …` build line split, and the
  stale `/tutorials/13-tcpconnect` link corrected. It is otherwise identical to
  `draft/media/2026-11-20/13-tcpconnlat/devto.md` apart from that duplicated H1.
- `draft/media/2026-12-20/13-tcpconnlat/medium.md` — Medium draft record with the QA evidence.
- No `medium-dom.json`: the DOM capture was never taken, because the story page stayed behind
  the Cloudflare interstitial in the visible browser all run (see QA).

## Sequence state

Third item of the Medium tutorial gap the 2026-12-18 run re-opened. After this publish,
`check_media_ledger.py --show-missing --platform medium` still lists 26 tutorial READMEs, of
which **20 are publishable candidates**; earliest in sequence
`docs/tutorials/14-tcpstates/README.md`. `18-further-reading`, `tutorials/index.md`,
`compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay
non-candidates as index/reference pages or sub-pages of an already-published tutorial.
Related snapshot correction (third of this class after 12-18 and
12-19): `not-published.md` claimed tutorial 13's "Medium copy has been confirmed since 2023"
with no ledger row behind it; that line now records the 2026-12-20 publication.

## QA (channel swapped this run)

- Official RSS `medium.com/feed/@yunwei356` (197,624 bytes, 10 items) — **primary this run**:
  the story is the newest item, exact title, `pubDate Sun, 20 Dec 2026 00:11:37 GMT` equal to the
  API `publishedAt`, categories `ebpf`/`tutorial`/`linux`, 8 `<h4>` for the source's 5 `##` + 3
  `###`, 0 tables, 0 leaked fences, 3,049 words, 5 external links including the corrected slug,
  and **all 10 `<pre>` bodies byte-equal to the artifact's 10 fences** after `<br>`→newline and
  whitespace normalization (0 mismatches). Unlike 2026-12-19, the feed kept angle-bracket code
  text here, so no content had to be proved through a second channel.
- Public story page — **not readable in the visible browser**: three loads (two document
  reloads, 6–8 s waits) all returned the Cloudflare "Just a moment…" interstitial, Ray
  `a6ca802778ab6e82`, while a plain fetch of the same URL serves the full server-rendered story
  and 12-profile's story rendered unchallenged in the same session. Conclusion recorded in
  `platforms/medium.json`: the challenge follows this client path, not the URL, so it is not a
  story outage and not a reason to doubt the publish. No rendered-heading count and no
  clap/response baseline for `aac2a935ed41`.
- Image: Medium fetched and re-hosted the diagram at
  `cdn-images-1.medium.com/max/1024/0*m7Hx6glyPO7Y6yGW.png` (301 → `/v2/resize:fit:1024/…`, then
  200 `image/png`, 150,367 bytes); the story's only other `<img>` is the 1×1 stat pixel. This is
  the first tutorial of the series with an image, and it survived the API import.
- Feed lag re-measured: the first poll ~2.5 min after publish still listed the 2026-12-19 story;
  the new item appeared on a later poll. An empty first poll proves nothing.
- Cross-check on the two previous stories: `97ea55cf7fed` first post-publish checkpoint = exact
  title, self-canonical, single `h1`, 15 `pre` = the source's 15 code blocks, 0 claps (`--`) and
  no response count to a signed-out reader; `24b869824e96` still public, structure unchanged.

## Session state (visible browser, CDP 9222)

15th consecutive check with no repair needed; `Chrome/146.0.7680.31`; supervisor log unchanged
since `2026-12-19 09:41:05 Chromium ready … pid=113588`; `runuser` symlink fault not reproduced.
Signed out everywhere: Zhihu `/creator` → `/signin?next=%2Fcreator` (no `z_c0`); Juejin
`/creator/home` keeps its URL but renders the signed-out shell (登录/注册, 0 followers) — a
different presentation of the same logged-out state, not a partial login; DEV `/dashboard` →
`/dev.to/magic_links/new`; LinkedIn `/feed` → `/uas/login?session_redirect=…`; X guest, no
`auth_token`/`ct0`; Medium `/me/stories` → Cloudflare `Just a moment...`; no local
`MEDIUM_API_KEY` or `DEV_TO_API_KEY`. 23 Zhihu `排队` rows stay platform-`阻塞`.

## Ledger and gate

`platforms/medium.json`: new `published` row `medium-aac2a935ed41` (14 rows),
`confirmed_source_urls` += `docs/tutorials/13-tcpconnlat/README.md` (70 mappings), new 12-20
`browser_observations` entry (17), `pending_verification` extended with the client-path finding,
`third_party_mentions` += the daily.dev Lean card (2), `last_checked` → 2026-12-20.
`platforms/devto.json` (+12-20 observation: 95 articles flat, both tracked articles 0/0 and
self-canonical, no 429 this run), `platforms/hackernews.json` (+12-20 observation: three items
flat, seven-term Algolia zero proven by a control probe), `platforms/x.json` (+12-20 guest
reading 2/4/20/8/**2,060**, which retires the mirror's phantom repost drop) — all three with
`last_checked` → 2026-12-20. **Deferred 12-19 reconciliations done:** `lobsters.json` gains the
third-party `lobste.rs/s/6himy4` submission and moves off `last_checked: 2026-07-19`, and
`reddit.json.pending_verification` no longer claims there is no lobste.rs evidence. Round-trip
(`json.dumps(indent=2)` + final newline reproduces each file byte-for-byte) verified before every
write. Summary dates `sources.json`, `published.md` (LF), `not-published.md` (CRLF preserved),
`media/README.md:3` → 2026-12-20. Medium coverage **72 → 73/128** (84 confirmed entries); DEV
unchanged at 88/128. `python3 .github/publisher/media/check_media_ledger.py` → **exit 0**.

## Blocked actions and their exact missing condition

- Zhihu (23 rows) / Juejin / DEV / LinkedIn / X authoring: operator login on each visible
  profile.
- Medium editor-side follow-ups (canonical fields on `0f0a7e11dd73`/`7c5f45691ebd`,
  `59aff1cc69a5` pre-restructure body, two bare Mermaid blocks): Medium login — `/me/stories` is
  behind the Cloudflare interstitial and there is no local `MEDIUM_API_KEY`.
- Clap/response baselines for `97ea55cf7fed` and `aac2a935ed41`: a logged-in or non-challenged
  browser reading; a signed-out reader sees `--` and no response count.
- Repost/copy detection for tutorials 11, 12 and 13: a working general web engine — all four
  `web_search` providers failed this run.
- Social replies (LinkedIn `activity-7528503602819149824`, the bpftime asks surfaced by the
  radar): no publishing authority for social replies in a patrol.

## Radar findings

See `community-feedback.md` § 2026-12-20 for the full checkpoint. Headlines:
`maxgio92/xcover#266` turned a bpftime seccomp round trip into a measured 11% loader improvement
(batch the records per `epoll_wait` in the syscall server); `trentas/ptop#218` closed, so the
bpftime privilege argument is now settled in-kernel while only the cost argument remains;
`thecandylane/ref-radar-data#422` records bpftime as prior art for agents; our own
`iovisor/ubpf#844`–`#847` hardening PRs are new upstream surface; article-level echo is flat and
HN's zero is proven rather than a filter artifact; the Nitter repost "drop" was a mirror
artifact, corrected by the browser `aria-label`.

## Next concrete action

Next patrol may publish `docs/tutorials/14-tcpstates/README.md` to Medium in sequence order if
that day's LA slot is free (Medium is the only login-free lane, 20 candidates left). That
artifact needs six real repairs, which the DEV copy `4ggl` already applied — the inline fence at
`:49-50` that swallows `} dports SEC(".maps");`, the stray opening backtick at `:176`, the fused
`Instructions:` heading at `:252`, the stray quotes around the two `tcpstates` rows at
`:303-304`, the fence leak after `framework.".` at `:351-352`, and the fused `|512 -> 1023`
histogram row at `:389` — plus the duplicated H1; see
`draft/media/2026-11-21/14-tcpstates/devto.md`. Also due on the next browser-capable run: the
clap/response baselines for the two December stories. Zhihu resumes from
`docs/blog/posts/agentcgroup-characterization.zh.md` after operator login. Watch for a
`publish-posts.yml` schedule event on Tuesday 2026-12-22 (declared trigger `cron: '00 7 * * 2'`;
all observed schedule events so far are off-schedule).
