# Run log — 2026-12-19

## Mode

Manual patrol: the user invoked `eunomia-content-patrol` to execute the run end to end, so
`排队` authority applies to authorized work. Window opened `2026-12-19T00:01Z`
= LA 2026-12-18 16:01 PST. Children invoked: `eunomia-social-radar` (via two scout subagents,
`SiteCheck` and `EchoSearch`) and `medium-publisher` (the Medium publication), with the
`publish-posts` secret-backed workflow as the Medium channel.

## Published

- `docs/tutorials/12-profile/README.md` → Medium
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-12-using-ebpf-program-profile-for-performance-analysis-97ea55cf7fed>
  (story `97ea55cf7fed`, `publishStatus: public`, `2026-12-19T00:16:16.398Z` = LA 2026-12-18
  16:16 PST, **uses the LA 12-18 normal slot**; tags `tutorial`/`ebpf`/`linux`;
  `canonicalUrl` empty, page self-canonicalizes). `publish-posts` run `50416402422`
  (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `c21c4750108`) succeeded;
  queue emptied by bot commit `8c6e57a739e`, no `(fetch first)` rejection.

## Prepared artifacts

- `draft/media/2026-12-19/12-profile/medium-upload.md` (431 lines / 18,659 bytes) — a
  byte-identical copy of the source (429 lines / 18,575 bytes, sha256
  `227592390c9caebf699eba0d0bf8e1937621bafc3197aef6885cec8608de69a8`) plus **one** delta: the
  duplicated H1 (`diff` is exactly `2a3,4`). This source needs no content repair, unlike
  `4-opensnoop`, `8-exitsnoop` and `11-bootstrap`; its DEV copy `4im2` was likewise a
  byte-identical source copy.
- `draft/media/2026-12-19/12-profile/medium.md` — Medium draft record with both QA channels.

## Sequence state

Second item of the Medium tutorial gap the 2026-12-18 run re-opened. After this publish,
`check_media_ledger.py --show-missing --platform medium` still lists 26 tutorial READMEs, of
which **21 are publishable candidates**; earliest in sequence
`docs/tutorials/13-tcpconnlat/README.md`. `18-further-reading` is a directory index and
`tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and
`42-xdp-loadbalancer/connect.md` are reference pages or sub-pages of an already-published
tutorial, so they stay non-candidates. Related snapshot correction: `not-published.md` claimed
this source's "Medium copy has been confirmed since 2023" with no ledger row behind it; that
line now records the 2026-12-19 publication.

## QA (both channels)

- Public story DOM — **not** Cloudflare-challenged, so this is the primary reading: exact
  `<title>`/single `h1`, `link[rel=canonical]` = self, 15 `pre`, 5 content headings for the
  source's 2 `##` + 3 `###`, 0 tables, 0 leaked fences, 0 content images, 2,297 words. All 15
  captured `pre` bodies compare byte-equal to the 15 source fences after whitespace
  normalization — zero mismatches — and the angle-bracket code text (`#include <bpf/…>`,
  `v8::internal::ParserBase<v8::internal::PreParser>`, `Option<i32>`) and Rust identifiers
  (`blazesym` ×4, `libbpf_rs` ×3, `fn main()`) are intact.
- Official RSS `medium.com/feed/@yunwei356` (194,950 bytes, 10 items, newest = this story):
  exact title, `pubDate Sat, 19 Dec 2026 00:16:16 GMT`, 3 tags, 15 `<pre>`, 0 tables, only
  `<img>` = the 1×1 stat pixel, all five external links; token diff against the artifact
  ratio 0.9859 over 21 opcode groups, all mechanical. The feed drops angle-bracket text inside
  `pre` (its `pre` bodies carry no `code` element, so a tag-stripping normalizer eats them) —
  recorded as a **feed-rendering** artifact, not a content defect, because the DOM channel
  proves the stored text.
- Feed lag measured: ~2.5 min after publish the feed still listed the 2026-12-18 story; the new
  item appeared only after a further 150 s. An empty first poll proves nothing.
- `/me/stories` this run: signed-out shell (`No stories in draft.`), no interstitial. Third
  distinct state for this surface (12-13/12-14/12-17/12-18 = Cloudflare challenge; 12-16 and
  today = signed-out shell). Story pages were unchallenged in both states.

## Session state (visible browser, CDP 9222)

14th consecutive check with no repair needed; `Chrome/146.0.7680.31`; supervisor log unchanged
since `2026-12-17 09:15:09 Chromium ready … pid=83949`; `runuser` symlink fault not reproduced.
Signed out everywhere: Zhihu `/creator` → `/signin?next=%2Fcreator`; Juejin `/creator/home` →
`juejin.cn/`; DEV `/dashboard` → `/dev.to/magic_links/new`; LinkedIn `/feed/` →
`/login/?session_redirect=…`; X guest, no `auth_token`/`ct0`; no local `MEDIUM_API_KEY` or
`DEV_TO_API_KEY`. 23 Zhihu `排队` rows stay platform-`阻塞`.

## Ledger and gate

`platforms/medium.json`: new `published` row `medium-97ea55cf7fed` (13 rows),
`confirmed_source_urls` += `docs/tutorials/12-profile/README.md` (69 mappings), new 12-19
`browser_observations` entry (16), `pending_verification` item 3 extended with the 12-19
signed-out-shell reading, `last_checked` → 2026-12-19. `platforms/x.json` (+12-19 guest observation,
views-only drift on the lean-proofs post, `last_checked` → 2026-12-19), `platforms/hackernews.json`
(+12-19 observation: three items flat, Algolia zero at both cutoffs), `platforms/devto.json`
(+12-19 observation: 95 articles flat, both articles 0/0 and self-canonical, and the 429-then-200
rate-limit note). Summary dates `sources.json`,
`published.md` (LF), `not-published.md` (CRLF), `media/README.md:3` → 2026-12-19.
Medium coverage **71 → 72/128** (82 confirmed entries); DEV unchanged at 88/128.
`python3 .github/publisher/media/check_media_ledger.py` → **exit 0**.

## Blocked actions and their exact missing condition

- Zhihu (23 rows) / Juejin / DEV / LinkedIn / X authoring: operator login on each visible
  profile.
- Medium editor-side follow-ups (canonical fields on `0f0a7e11dd73`/`7c5f45691ebd`,
  `59aff1cc69a5` pre-restructure body, two bare Mermaid blocks): Medium login — `/me/stories`
  is a signed-out shell or a Cloudflare challenge, and there is no local `MEDIUM_API_KEY`.
- Social replies (LinkedIn `activity-7528503602819149824`, and the bpftime asks surfaced by the
  radar below): no publishing authority for social replies in a patrol.

## Radar findings

See `community-feedback.md` § 2026-12-19 for the full checkpoint. Headlines:
`agentic-os-org/ANOLISA` is a downstream fork of AgentSight (700 stars, active 12-18);
`maxgio92/xcover#264-266` is a successful bpftime spike carrying three concrete upstream asks;
`trentas/ptop#212` narrows bpftime's privilege pitch on kernels ≥ 6.6;
`yanet-platform/yanet2#3880` retired a bpftime component over two 404 prebuilt downloads;
article-level echo is flat, and the daily.dev impression counter turned out to be readable
without login, which corrects the 12-18 note.

## Next concrete action

Next patrol may publish `docs/tutorials/13-tcpconnlat/README.md` to Medium in sequence order if
that day's LA slot is free (Medium is the only login-free lane, 21 candidates left). That
artifact will need three real repairs, which the DEV copy already applied — the relative image
at `README.md:34`, the fused `.bpf.o".GEN-SKEL` at `:544`, and the stale `/tutorials/13-tcpconnect`
slug at `:573` — plus the duplicated H1. Zhihu resumes from
`docs/blog/posts/agentcgroup-characterization.zh.md` after operator login. Watch for a
`publish-posts.yml` schedule event on Tuesday 2026-12-22 (declared trigger `cron: '00 7 * * 2'`;
all observed schedule events so far are off-schedule). Ledger-only follow-ups: add daily.dev
`21ykpxocc`, add the 2026-10-17 Lobsters submission (`lobste.rs/s/6himy4`) and refresh
`lobsters.json.last_checked`, and correct the `reddit.json` line asserting there is no lobste.rs
evidence.
