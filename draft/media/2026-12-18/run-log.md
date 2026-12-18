# Run log — 2026-12-18

## Mode

Manual patrol: the user invoked `eunomia-content-patrol` to execute the run end to end, so
`排队` authority applies to authorized work. Window opened `2026-12-18T00:02:59Z`
= LA 2026-12-17 16:02 PST. Children invoked: `eunomia-social-radar` (via two scout subagents,
`SiteCheck` and `EchoSearch`), `medium-publisher` (the Medium publication), plus the
`publish-posts` secret-backed workflow as the Medium channel.

## Published

- `docs/tutorials/11-bootstrap/README.md` → Medium
  <https://medium.com/@yunwei356/ebpf-tutorial-by-example-11-develop-user-space-programs-with-libbpf-and-trace-exec-and-exit-24b869824e96>
  (story `24b869824e96`, `publishStatus: public`, `2026-12-18T01:02:19Z` = LA 2026-12-17
  17:02 PST, **uses the LA 12-17 normal slot**; tags `tutorial`/`linux`/`ebpf`;
  `canonicalUrl` empty, page self-canonicalizes). `publish-posts` run `50197515019`
  (`platforms=medium`, `publish_count=1`, `draft_only=false`) succeeded in 74 s; queue emptied
  by bot commit `d1193d04b68`.

## Prepared artifacts

- `draft/media/2026-12-18/11-bootstrap/medium-upload.md` (22,733 bytes) — source copy
  (635 lines / 22,629 bytes) + three mechanical fixes identical to DEV `2mci` (split fused
  `if (start_ts)` at 125; drop the glued inline fence at 269; drop the stray `".` at 617)
  + duplicated H1 for Medium's title-strip behaviour.
- `draft/media/2026-12-18/11-bootstrap/medium.md` — Medium draft record.

## The real finding: the Medium gap was never exhausted

12-13 through 12-17 each recorded "巡检补入 Medium 已无候选", but every one of those runs
counted `blog_posts_en` only. Over the full Medium target set, **23 English tutorial READMEs
have no Medium ledger row, and 22 of the 23 are already syndicated on DEV** — being on DEV is
what proves it is a publication gap rather than an unsuitable-source decision.
`check_media_ledger.py --show-missing --platform medium` lists `11-bootstrap` first in
tutorial order. Remaining gaps: 22, earliest in sequence `docs/tutorials/12-profile/README.md`;
`docs/tutorials/18-further-reading/README.md` is a directory index and stays unpublishable.

Related snapshot defect corrected: `not-published.md:211` claimed this source's "Medium copy
has been confirmed since 2023". No evidence supports it — no `medium.json` row, no
`published.md` Medium row for the exact title, and it is absent from the account's full
enumeration. The note now records the 2026-12-18 publication, and the file warns that the
other `Medium copy was confirmed earlier` notes are unverified without a ledger row.

## QA (both channels)

- Official RSS `medium.com/feed/@yunwei356` (200, 192,419 bytes, 10 items, newest = this
  story): exact title, `pubDate Fri, 18 Dec 2026 01:02:19 GMT`, 3 tags, **19 `<pre>` = the
  source's 19 code blocks**, 9 headings = source 7 `##` + 2 `###`, no leftover ``` inside
  `<pre>`, 0 tables, the only `<img>` is Medium's 1×1 RSS stat pixel, all three external links
  retained.
- Public story DOM — **not** Cloudflare-challenged this run (the editor surface `/me/stories`
  *was* challenged, Ray `a6b9e84858ce67ca`; not contradictory, same split as 12-17): exact
  `<title>`/`h1`, `link[rel=canonical]` = self, `article` 19 `pre`, glued-fence defect absent,
  ~2,977 words.

## Session state (visible browser, CDP 9222)

13th consecutive check with no repair needed; `Chrome/146.0.7680.31`; supervisor
`2026-12-17 09:15:09 Chromium ready … pid=83949` (clean `rc=0` restart, `runuser` fault not
reproduced). Signed out everywhere: Zhihu `/creator` → `/signin?next=%2Fcreator` (no `z_c0`);
Juejin `/creator/home` → `juejin.cn/`; DEV `/dashboard` → `/dev.to/magic_links/new` (no
`DEV_TO_API_KEY`); LinkedIn `/feed/` → `/login/?session_redirect=…`; X guest, no
`auth_token`/`ct0`; Medium no `MEDIUM_API_KEY`. 23 Zhihu `排队` rows stay platform-`阻塞`.

## Radar findings (full checkpoint in `community-feedback.md`)

- **Dated-route contradiction resolved.** Hyphen forms are dead: `curl` and a visible browser
  navigation both give 404 "This page does not exist" with no canonical for
  `/blog/2026-07-10/schedcp-agentic-linux-scheduler/` and `/blog/2026-11-06/ai-lean-proof-checking-cost/`;
  slash forms are 200 self-canonical; `sitemap.xml` is slash-only. 12-15/12-16/12-17's "hyphen
  200 + self-canonical" lines were the display-hyphen false-positive class
  (`community-feedback.md:59`). Ledger `canonical_url` values citing hyphen dated URLs need
  re-verification when next touched.
- **New third-party echoes:** cilium/ebpf PR #2170 (2026-12-14) credits our
  `tutorials/features/bpf_arena/` page as the reason for the author's tool and reports a real
  arena `Memory()` bug; `isovalent/ebpf-docs#304` cites our eBPF Q&A page; `Gthulhu/docs#22`
  is a reciprocal cross-post; eBPFOS cited as evidence in `layerfs-project#354/#358` and
  `ref-radar-data#197`. Zero echo of the three December articles in-window.
- **Search degraded again:** all `web_search` providers failed (`hub ps`
  `omp.browser.headless: failed exit=21`, 4th consecutive). Null echoes come from working
  APIs (GitHub search, HN Algolia, Lobsters JSON), not from engines; engine-indexed blogs,
  Reddit, LinkedIn, Juejin and Zhihu were uncovered.
- **daily.dev provenance correction:** the `vav3wjt36` card ingests the **July site article**
  (`published: 2026-08-11`, `source_url` uses the now-404 hyphen route), not the 2026-12-14
  Medium story; 12-17's label was wrong. Counters today: 0 upvotes, no comments, 3 impressions.
- **LinkedIn reply candidate** (needs explicit authorization, not patrol-authorized):
  Zhicheng Zhao's guest-visible unanswered question on
  `activity-7528503602819149824` about parallelizing the checker vs changing proof style.
  Guest counters moved 41→23 Reactions vs 12-17; recorded as an observation only.
- HN flat (`50755000` 13 pts / 1 child answered in-thread, `50766386` 2/0, `50385391` 2);
  X guest counters +5 views on the lean post, profile 1,898 / 2,612 / 1,974 (+1 / +1 / −1).

## Ledger and gate

`platforms/medium.json` (new row `medium-24b869824e96`, `confirmed_source_urls` += source,
12-18 observation, daily.dev note corrected, `pending_verification` item 3 extended,
`last_checked` → 2026-12-18); `platforms/devto.json`, `platforms/hackernews.json`,
`platforms/linkedin.json` (12-18 observations; DEV self-canonical syndication count unchanged
— no DEV publish this run); `platforms/x.json` (`last_checked` 2026-11-16 → 2026-12-18 and a
new `browser_observations` key; X guest-counter reads had only ever lived in
`community-feedback.md`). Summary dates `sources.json`, `published.md` (LF),
`not-published.md` (CRLF), `media/README.md:3` → 2026-12-18.
Medium coverage **70 → 71/128** (80 confirmed entries); DEV unchanged.
`python3 .github/publisher/media/check_media_ledger.py` → **exit 0**.

## Blocked actions and their exact missing condition

- Zhihu (23 rows) / Juejin / DEV / LinkedIn / X authoring: operator login on each visible
  profile.
- Medium editor-side follow-ups (canonical fields on `0f0a7e11dd73`/`7c5f45691ebd`,
  `59aff1cc69a5` pre-restructure body, two bare Mermaid blocks): Medium login; `/me/stories`
  is behind the Cloudflare challenge and no local `MEDIUM_API_KEY`.
- LinkedIn reply to Zhicheng Zhao: no publishing authority for social replies.

## Next concrete action

Next patrol may publish `docs/tutorials/12-profile/README.md` to Medium in sequence order if
that day's LA slot is free (Medium is the only login-free lane, 22 gaps left). Zhihu resumes
from `docs/blog/posts/agentcgroup-characterization.zh.md` after operator login. Watch for a
`publish-posts.yml` schedule event on Tuesday 2026-12-22 (declared trigger `cron: '00 7 * * 2'`;
all observed schedule events so far are off-schedule). Re-verify ledger `canonical_url` fields
that cite hyphen dated blog URLs.
