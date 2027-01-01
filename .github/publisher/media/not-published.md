# Not Published / Pending Media Ledger

Last checked: 2027-01-02

This file tracks source posts that still need platform work. The latest checked `.github/publisher/posts_queue.txt` is empty; historical rows below are retained as candidate-source tracking, not proof that Medium/Dev.to are still queued.

For full per-platform counts across all configured source files, run `python .github/publisher/media/check_media_ledger.py --show-missing`. The canonical machine-readable ledger uses one JSON file per platform under [`platforms/`](platforms/).

2027-01-02 (Medium 35-user-ringbuf published; four queued browser items blocked on sign-in): `publish-posts` run 53190536519 (dry run 53190476669 first, head `da513d43729`, queue cleared by bot commit `b4bb50a`) published `docs/tutorials/35-user-ringbuf/README.md` to Medium at 2027-01-01T19:50:31.736Z (2027-01-02 local +08; LA 2027-01-01 11:50 PST) as story `5945577563cb` (<https://medium.com/@yunwei356/ebpf-development-practices-asynchronously-send-to-kernel-with-user-ring-buffer-5945577563cb>, topics `ebpf`/`linux`/`tutorial`, `publishStatus: public`, self-canonical), from `draft/media/2027-01-01/35-user-ringbuf/medium-upload.md` (source plus one duplicated H1). Visible public-page QA passed: exact H1, 8 `h3`, 6 `pre`, self-referential canonical/`og:url`; official RSS still served its 19:48:10 GMT pre-publish cache, so the feed body diff is pending cache refresh. The 2027-01-02 radar found Juejin, Zhihu, X and LinkedIn all signed out in the visible profile, so the four queued ModelOS browser rows stay open and this Medium tutorial-gap fill (next after 33-funclatency) was the first eligible action. Next Medium candidate: `docs/tutorials/37-uprobe-rust/README.md` (diff the English source against its DEV copy before drafting).

2027-01-01 (ModelOS published on DEV and Medium; queue emptied): the queue's two top rows were executed end to end. DEV published `docs/blog/posts/modelos.md` at 2027-01-01T00:14:28Z as article `5427948` (<https://dev.to/yunwei37/modelos-what-if-the-operating-system-managed-models-instead-of-processes-3jii>, tags `ai, gpu, rust, linux`, reading time 9, self-canonical), which spends the LA 2026-12-31 normal slot, and Medium published the same source at 2027-01-01T00:17:05.695Z as story `0d7acaf8babd` (<https://medium.com/@yunwei356/modelos-what-if-the-operating-system-managed-models-instead-of-processes-0d7acaf8babd>, topics `gpu`/`ai`/`rust`, self-canonical), which redeems the one catch-up slot still open since LA 2026-12-01 — it had waited a month only because Medium cannot publish twice on one LA day and no second platform was executable then (`draft/media/2026-12-03/run-log.md:55`); the two publications are on different platforms, so the one-per-platform-per-LA-day rule holds. Both bodies were verified rather than assumed: DEV's public `body_markdown` compares exactly equal to the artifact after `publish.py`'s strip (13,494 characters both sides), and Medium's official feed carries the story as the newest item with the artifact's 7 headings, its 1 TL;DR blockquote, no fence or Mermaid residue, its 4 content links, the 3 figures re-hosted on `cdn-images-1`, and all 39 body paragraphs present under strict canonicalisation. `.github/publisher/posts_queue.txt` is empty again (bot commits `5aaaada0140` and the Medium run's clearing commit); the four remaining 2026-12-31 rows (掘金, 知乎, X, LinkedIn) stay queued and platform-blocked: the visible browser session is signed out of 知乎 and 掘金 and LinkedIn, and X's status page returns `We couldn't any information for @yunwei37` (HTTP 400, rate-limited). Machine coverage after this run: Medium 85/130 English sources, DEV 89/130, 知乎 68/114, 掘金 78/114.
Open platform item: the Medium editor-side `canonical_url` fix still needs a logged-in Medium profile (the token cannot set it, and API-created stories stay self-canonical), so both new items are self-canonical by design rather than by oversight. Source-side, unchanged: `docs/tutorials/xpu/flamegraph/README.md:713-714` still has the two NVIDIA developer/insights links returning 404 (see the 2026-12-12 DEV row), and the patrol does not edit `docs/**`. Next Medium candidate: the Medium upload text for eBPF Tutorial by Example 35: Using User Ring Buffer (`docs/tutorials/35-user-ringbuf/README.md`, unmapped on Medium, DEV copy `4fef` from 2024-10-15) is prepared at `draft/media/2027-01-01/35-user-ringbuf/medium-upload.md` — 227 lines, 12,361 bytes, sha256 `29539abefdbbf57e…`, the English source plus one duplicated H1 (`diff` = `2a3,4`) — but Medium is done for LA 2026-12-31, so it is the candidate for the next LA day, and a queued row still takes precedence over it.
2026-12-31 (ModelOS): added the bilingual ModelOS technical blog (`docs/blog/posts/modelos.md` and `docs/blog/posts/modelos.zh.md`, linking to <https://arxiv.org/abs/2612.35986> and <https://github.com/yunwei37/modelos>) and queued six platform tasks at the top of `draft/plan/publishing-queue.zh.md` (DEV, Medium, Juejin, Zhihu, X, LinkedIn). `.github/publisher/posts_queue.txt` stays empty so the scheduled publisher does not send unrewritten relative `imgs/modelos-*.png` links or raw Mermaid fences; prepare per-platform artifacts under `draft/media/` before dispatching.

2026-12-31: the `publish-posts` workflow (run 52867569171, head `85d588aad3a`, queue cleared by bot commit `21cc93dca4b`)
published `docs/tutorials/33-funclatency/README.md` to Medium (<https://medium.com/@yunwei356/measuring-function-latency-with-ebpf-e5e5dd4c41b6>,
`2026-12-31T00:06:54.591Z` = LA 2026-12-30 16:06 PST, story id `e5e5dd4c41b6`, `publishStatus: public`), using the LA 12-30 normal slot.
Prepared from `draft/media/2026-12-31/33-funclatency/medium-upload.md` (193 lines, 10,346 bytes, sha256 `735dd05f…`) = the source
(191 lines, 10,306 bytes, sha256 `03ec8031…`, unchanged since `34eb7423d73`) plus one duplicated H1 (`diff` = `2a3,4`). Unlike
2026-12-28/29/30 there was no DEV artifact in the repository to build on - `draft/media/2026-09-29/33-funclatency/` holds only the
Juejin Chinese artifact - and DEV's public `body_markdown` (article `2020904`, published `2024-09-30T17:47:47Z`, a date the visible
DEV page's `<time datetime>` confirms) is a subset of the source: it drops the `> The complete source code: …/tree/main/src/33-funclatency`
blockquote the source carries at `:7`. A DEV-side omission is not a repair, so the Medium copy came from the English source and carries
no DEV delta; apart from that line the two English copies say the same thing. Medium coverage is now 84 of 129 English sources - the
denominator rose from 128 today because `docs/blog/posts/ebpfos.md` landed on `main`, a new unmapped English blog source that is not
queued - and the checker lists 14 unmapped English tutorial paths, of which 9 are publish candidates (`35-user-ringbuf` next, then
`37-uprobe-rust`, `39-nginx`, `40-mysql`, `42-xdp-loadbalancer/README.md`, `44-scx-simple`, `49-hid`, `bpftrace-tutorial`,
`xpu/flamegraph`) and 5 are not (`18-further-reading` directory index, `38-btf-uprobe/test-verify` and
`42-xdp-loadbalancer/connect.md` sub-pages, `compatibility.md` and `index.md` reference pages). The LA 12-01 catch-up slot stays
unredeemed: Medium cannot publish twice on the same LA day and no other platform is executable (Zhihu still has no `z_c0`; Juejin, DEV,
LinkedIn and X are signed out, and neither Juejin nor DEV has a candidate left in the queue). Body QA passed on the official feed
(`lastBuildDate Thu, 31 Dec 2026 00:10:00 GMT`, ~3 min after publication): newest item, `pubDate` second-for-second with the API,
3 `pre` equal to the 3 artifact fences line-for-line (112 lines), 8 `h4` = the source's 5 `##` + 3 `###`, 0 H1, 0 tables, 0 leftover
fences, the only `img` the `/_/stat` counter pixel because this source has no image, and the 6 content URLs identical to the artifact's
6 and all returning 200. The public page sat behind the Cloudflare interstitial at 00:13Z, 00:14:37Z, 00:14:52Z, 00:17:44Z and
00:20:53Z and cleared by itself at 00:28:26Z - the fastest December pass - after which `eunomia-social-radar` closed every visible check
on the first clear load: exact rendered title, exactly one `h1`, `link[rel=canonical]` = `og:url` = the story's own URL, the source's
5 `##` + 3 `###` as eight headings in order (Medium flattens both levels to `h3` in the DOM, unlike the feed's `h4`), 3 `pre`, 0 tables,
0 content images, 0 claps / 0 responses, and a signed-out exact-title search returning this story alone, so nothing is carried from this
run on Medium. One defect stays open and it belongs to the source, not the platform: `README.md:185-187` splits a sentence into `This` /
blank line / ` blog post covered …`, and both the Medium story and <https://eunomia.dev/tutorials/33-funclatency/> render it as two
paragraphs, so the repair belongs in `docs/tutorials/33-funclatency/README.md`, which the patrol does not edit.

2026-12-30: the `publish-posts` workflow (run 52643416306, head `db3fb4a07c0`, queue cleared by bot commit `eb9aff569ff`)
published `docs/tutorials/29-sockops/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-development-practices-accelerating-network-request-forwarding-with-sockops-72c96c0c6093>,
`2026-12-30T00:11:25.106Z` = LA 2026-12-29 16:11 PST, story id `72c96c0c6093`, `publishStatus: public`), using the LA 12-29 normal slot.
Prepared from `draft/media/2026-12-30/29-sockops/medium-upload.md` (263 lines, 15,218 bytes, sha256 `e36d247d…`) = the DEV
artifact `draft/media/2026-11-29/29-sockops/devto.md` plus one duplicated H1 (`diff` = `2a3,4`); the source
`docs/tutorials/29-sockops/README.md` (sha256 `44d71a27…`) is unchanged since that DEV copy, and the artifact's only content delta
is DEV's `:21` rewrite of the relative `![merbridge](merbridge.png)` into `https://eunomia.dev/_content-assets/docs/tutorials/29-sockops/merbridge.png`
(200) - mechanically necessary on Medium too, so the URL stays absolute. Medium coverage is now 83 of 128 English sources; the
checker lists 15 unmapped English tutorial paths, of which 10 are publish candidates (`33-funclatency` next; corrected by the 2026-12-31 entry above - that DEV copy exists
(article `2020904`, `2ogk`, published `2024-09-30T17:47:47Z`) but its artifact is not in this repository, and the article id
`5141742` named here is `3o09`; then `35-user-ringbuf`, `37-uprobe-rust`, `39-nginx`, `40-mysql`, `42-xdp-loadbalancer/README.md`,
`44-scx-simple`, `49-hid`, `bpftrace-tutorial`, `xpu/flamegraph`) and 5 are not (`18-further-reading` directory index,
`38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` sub-pages, `compatibility.md` and `index.md` reference pages).
The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice on the same LA day and no other platform is executable.
Body QA passed on the official feed (`lastBuildDate Wed, 30 Dec 2026 00:18:44 GMT`, ~7 min after publication): newest item,
`pubDate` second-for-second with the API, 3 tags, 13 `pre` equal to the 13 artifact fences line-for-line (123 lines),
8 `h4` = the source's 3 `##` + 5 `###`, 0 tables, 0 leftover fences, 9 content URLs identical to the artifact's 9 and all
returning 200, 2,001 words, `&lt;bpf/bpf_helpers.h&gt;` intact, and the merbridge image re-hosted on `cdn-images-1.medium.com`.
The public Medium HTML surface was gated for the patrol window (profile 00:02Z, story page 00:11Z / 00:27Z / 00:46Z, each a
258-character Cloudflare shell) while the API and feed answered, and cleared by itself at ~01:05Z - ~63 minutes after the
first blocked load, the same self-clearing pattern as 2026-12-29. The radar then closed every carried check: rendered title
exact, exactly one `h1`, `link[rel=canonical]` = `og:url` = the story's own URL, 8 body headings = the source's 3 `##` +
5 `###`, 13 `pre`, 0 tables, the re-hosted merbridge image decoding (`naturalWidth` 699, served from `miro.medium.com`),
0 claps / 0 responses, and signed-out `search/posts?q=` at 01:13Z returned this story as the only match for the title.
Nothing is carried from this run on Medium.
Real execution exception: the first dispatch (run 52642296866) failed before any API call with `Error: Post file not found`
because stale-tree commit `9c60ae1aba2` (2026-12-28 19:21 -0800, message about ebpf-qa wording) had deleted 8,716 lines from
`main`, including this folder, the queue, every December `draft/media/**` record, three skill files, the public contact email
and three weekly report pages. The media workflow's files were restored forward in `db3fb4a07c0` (no revert, per the rule);
the rest is filed as issue #239. Nothing was double-published: the failed run never reached the Medium API.

2026-12-29: the `publish-posts` workflow (run 52414749659, head `da702cbac84`, queue cleared by bot commit `73581ae8ce0`)
published `docs/tutorials/28-detach/README.md` to Medium (<https://medium.com/@yunwei356/running-ebpf-after-application-exits-the-lifecycle-of-ebpf-programs-29e6a9c6155e>,
`2026-12-29T00:12:43.804Z` = LA 2026-12-28 16:12 PST, story id `29e6a9c6155e`, `publishStatus: public`), using the LA 12-28 normal slot.
Prepared from `draft/media/2026-12-29/28-detach/medium-upload.md` = the English source plus one duplicated H1 (`diff` = `2a3,4`);
DEV's artifact `draft/media/2026-11-28/28-detach/devto.md` is byte-identical to the source, so no content repair was needed and the
two English copies necessarily say the same thing. Medium coverage is now 82 of 128 English sources; the checker lists 16 unmapped
English tutorial paths, of which 11 are publish candidates (`29-sockops` next, DEV copy already in the repository; then
`33-funclatency`, `35-user-ringbuf`, `37-uprobe-rust`, `39-nginx`, `40-mysql`, `42-xdp-loadbalancer/README.md`, `44-scx-simple`,
`49-hid`, `bpftrace-tutorial`, `xpu/flamegraph`) and 5 are not (`18-further-reading` directory index,
`38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` sub-pages, `compatibility.md` and `index.md` reference pages).
The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice on the same LA day and no other platform is executable.
Body QA passed on the official feed (6 `pre` equal to the 6 artifact fences, 7 headings, 0 tables, 8 content URLs). The public
Medium HTML page sat behind the Cloudflare interstitial from 00:13Z (17 story loads plus `/p/<id>`, the profile and signed-out
search) and cleared on its own at ~01:39Z, inside the same window: the radar then read the rendered title, `h1`,
`link[rel=canonical]` and `og:url` of all five December stories as self-referential, with 0/0 claps and responses for this
story and 7 claps / 1 response for `ff9bdd9268f3`, so nothing is carried from this run on Medium.
Link check, and a retraction: all three `References` links are live - `https://facebookmicrosites.github.io/bpf/blog/2018/08/31/object-lifetime.html` returns 200 and `https://bpfman.io/main/blog/2023/09/07/bpfman-a-novel-way-to-manage-ebpf`
returns 200 through a 301 to its trailing-slash form - and those slash-dated paths are what the source itself carries at
`README.md:129-130`. An interim claim earlier in this run, that two of them 404'd through hyphenated date paths, is retracted:
it came from probing URLs transcribed out of collapsed display output, which renders `/2018/08/31/` as `2018-08-31`
(the class `community-feedback.md:59` records). No upstream repair is needed for this source.

2026-12-28: the `publish-posts` workflow (run 52193059855, head `cf48c6cc745`, queue cleared by bot commit `dc6252b6d18`)
published `docs/tutorials/24-hide/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-practical-tutorial-hiding-process-or-file-information-800b4b1882f0>,
`2026-12-28T00:11:54.745Z` = LA 2026-12-27 16:11 PST, story id `800b4b1882f0`, `publishStatus: public`), using the LA 12-27 normal slot;
the second dispatched run 52193128754 found the queue already empty and published nothing, so there is no duplicate story.
Prepared from `draft/media/2026-12-28/24-hide/medium-upload.md` (the DEV artifact `draft/media/2026-11-27/24-hide/devto.md`
plus one duplicated H1). Medium coverage is now 81 of 128 English sources; the checker lists 17 unmapped English tutorial paths, of which
12 are publish candidates (`28-detach` next, DEV copy already in the repository; then `29-sockops`, `33-funclatency`,
`35-user-ringbuf`, `37-uprobe-rust`, `39-nginx`, `40-mysql`, `42-xdp-loadbalancer/README.md`, `44-scx-simple`,
`49-hid`, `bpftrace-tutorial`, `xpu/flamegraph`) and 5 are not (`18-further-reading` directory index,
`38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` sub-pages, `compatibility.md` and `index.md` reference pages). The LA 12-01 catch-up slot stays unredeemed:
Medium cannot publish twice on the same LA day and no other platform is executable.
2026-12-27: the `publish-posts` workflow (run 52029623275, head `448c487a58a`) published `docs/tutorials/22-android/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-using-ebpf-programs-on-android-45aafc85f19f>, `2026-12-27T00:10:40.150Z` = LA 2026-12-26 16:10 PST, story id `45aafc85f19f`, `publishStatus: public`) from `draft/media/2026-12-27/22-android/medium-upload.md`, so it is no longer a Medium gap; the queue was emptied by bot commit `6ebf2e13124`. The upload is the DEV artifact `draft/media/2026-11-26/22-android/devto.md` plus the duplicated H1 (`diff` = `2a3,4`), so the one content change against the English source is DEV's repair of `README.md:44`, where two list rows are fused into one bullet (`README.zh.md:42-43` keeps them separate); the rest of the source is structurally clean (1 H1 / 7 `##` / 1 `###` / 2 `####` / 4 `console` fences / 0 tables / 0 images / 0 Mermaid / 0 relative links), and its three `[^...]` footnote markers have no definitions, so they render literally on the canonical page, on DEV and now on Medium. This entry closes the warning at the end of the 2026-12-18 paragraph and the sentence in the 2026-11-26 paragraph: the Medium copy of this source had never been confirmed (`platforms/medium.json` held no `android` row, `git log -S 22-android -- platforms/medium.json` is empty, the readable snapshot carried only the Chinese Zhihu and Juejin copies plus the DEV copy, and the account feed had no such title), and it is now ledgered as `medium-45aafc85f19f`. After this publish `check_media_ledger.py` still lists 15 English tutorial READMEs with no Medium row; the next in sequence is `docs/tutorials/24-hide/README.md`, whose DEV copy `draft/media/2026-11-27/24-hide/devto.md` already carries two English-source repairs. `18-further-reading` is a directory index, and `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` are sub-pages rather than tutorials.

2026-12-26: the `publish-posts` workflow (run 51869672318, head `a0655af00cd`) published `docs/tutorials/21-xdp/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-21-programmable-packet-processing-with-xdp-4fcffcea43a9>, `2026-12-26T00:17:36.718Z` = LA 2026-12-25 16:17 PST, story id `4fcffcea43a9`, `publishStatus: public`) from `draft/media/2026-12-26/21-xdp/medium-upload.md`, so it is no longer a Medium gap; the queue was emptied by bot commit `f849f63c332`. The upload is the source plus the duplicated H1 (`diff` = `2a3,4`); the source is byte-identical to upstream `bpf-developer-tutorial/src/21-xdp/README.md` and structurally clean (1 H1 / 7 `##` / 6 `###` / 6 fences / 0 tables / 0 images / 0 relative links), so no repair was needed. The 2024 DEV copy (`47f7`, article 2021029) keeps its own H1 and omits the source's `> The complete source code:` blockquote; this Medium copy carries the current source including that blockquote. QA: the official feed and the visible public page both pass (exact title, 6 `<pre>` byte-equal to the artifact fences, 13 headings for 7 `##` + 6 `###`, 0 tables, 0 residual fences, 12 unique links live, `link[rel=canonical]` and `og:url` self-referential). 14 candidate Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/22-android/README.md`); `18-further-reading`, `tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates (index/reference pages or sub-pages of an already-published tutorial).

2026-12-25: the `publish-posts` workflow (run 51691708816, head `33786e99a11`) published `docs/tutorials/20-tc/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-20-tc-traffic-control-16af5b79674d>, `2026-12-25T00:10:23.481Z` = LA 2026-12-24 16:10 PST, story id `16af5b79674d`, `publishStatus: public`) from `draft/media/2026-12-25/20-tc/medium-upload.md`, so it is no longer a Medium gap; the queue was emptied by bot commit `d32cf2c3fbb`. The upload is the source plus the duplicated H1 (`diff` = `3a4,5`); the source is byte-identical to `draft/media/2026-11-25/20-tc/devto.md`, so the two English copies are necessarily the same text and no source repair was needed (0 tables, 0 images, 0 Mermaid, 0 relative links, all 6 fences labelled, 0 fused sentences), so neither Medium API defect applies. QA: the official feed carries the exact title with `pubDate Fri, 25 Dec 2026 00:10:23 GMT` (second-for-second with the API; the feed needed ~10 minutes to catch up), tags `tutorial`/`ebpf`/`linux`, 6 `<pre>` byte-identical to the 6 fences, 5 `<h4>` = the source's 5 `##`, 0 tables, 0 residual fences, the only image the stat pixel, 840 words, 7 distinct external links all reachable (`https://eunomia.dev/tutorials/20-tc` answers 308 and 200 on follow); the visible signed-out page rendered the exact `document.title` and `h1`, 6 `pre`, the 5 headings, 0 tables, only the 32px author avatar, and `link[rel=canonical]` + `og:url` self-referential. 15 publishable Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/21-xdp/README.md`); `18-further-reading`, `tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates (index/reference pages or sub-pages of an already-published tutorial).
2026-12-24: the `publish-posts` workflow (run 51470893082, head `205acf516f8`) published `docs/tutorials/19-lsm-connect/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-19-security-detection-and-defense-using-lsm-7010592f5b40>, `2026-12-24T00:13:40.527Z` = LA 2026-12-23 16:13 PST, story id `7010592f5b40`, `publishStatus: public`) from `draft/media/2026-12-24/19-lsm-connect/medium-upload.md`, so it is no longer a Medium gap; the queue was emptied by bot commit `944b0efccc3`. The upload is the DEV artifact `draft/media/2026-11-24/19-lsm-connect/devto.md` plus the duplicated H1 (`diff` = `2a3,4`), so the two English copies now say the same thing and the only content change against the source is DEV's repair of `README.md:154`. QA: the official feed carries the exact title with `pubDate Thu, 24 Dec 2026 00:13:40 GMT` matching the API to the second, 9 `<pre>` byte-identical to the 9 fences, 7 `<h4>` = the source's 7 `##`, 0 tables, 0 residual fences, the stat pixel as the only image and 8 distinct links all HTTP 200; the visible signed-out page rendered the exact title and `h1`, 9 `pre`, 7 body headings and both `wget-7061` rows inside the repaired trace block, and `link[rel=canonical]` plus `og:url` are self-referential. 16 candidate Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/20-tc/README.md`); `18-further-reading`, `tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates (index/reference pages or sub-pages of an already-published tutorial).
2026-12-23: recorded retroactively by the 2026-12-24 patrol. The `publish-posts` workflow (run 51205479517, head `e2bb99f52e3`) published `docs/tutorials/17-biopattern/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-17-count-random-sequential-disk-i-o-11f3ad3dbda6>, `2026-12-23T00:11:42Z` = LA 2026-12-22 16:11 PST, story id `11f3ad3dbda6`) from `draft/media/2026-12-23/17-biopattern/medium-upload.md`, and the queue was emptied by bot commit `443e635a902`. That run wrote no ledger row, no `confirmed_source_urls` mapping, no queue section, no `published.md` row and no social-radar checkpoint, which is why `docs/tutorials/17-biopattern/README.md` still appeared first among the missing Medium tutorials on 2026-12-24, why `check_media_ledger.py` went red for exactly these two rows once the ledger caught up, and why this file had no 2026-12-23 entry until now.
2026-12-22: the `publish-posts` workflow (run 50932480778) published `docs/tutorials/16-memleak/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-16-monitoring-memory-leaks-ff9bdd9268f3>, `2026-12-22T00:11:29.867Z`, story id ff9bdd9268f3) from `draft/media/2026-12-22/16-memleak/medium-upload.md`, so it is no longer a Medium gap. The upload is the source plus the duplicated H1 (`diff` = `2a3,4`) and two paragraph splits at `README.md:45` and `:297` that repair fused sentences still visible on the canonical page; DEV's 2024 copy (`1j3b`) carries both fusions, so no DEV repair set existed to copy. 18 candidate Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/17-biopattern/README.md`); `18-further-reading`, `tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates (index/reference pages or sub-pages of an already-published tutorial).
2026-12-21: the `publish-posts` workflow (run 50698692371) published `docs/tutorials/14-tcpstates/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-14-recording-tcp-connection-status-and-tcp-rtt-d9d3e3f9315f>, `2026-12-21T00:11:05.888Z`, story id d9d3e3f9315f) from `draft/media/2026-12-21/14-tcpstates/medium-upload.md`, so it is no longer a Medium gap. The upload is the DEV artifact `draft/media/2026-11-21/14-tcpstates/devto.md` plus the duplicated H1 (`diff` = `2a3,4`), so it carries the same six English-source repairs DEV `4ggl` made and the two platform copies now say the same thing. 19 candidate Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/16-memleak/README.md`); `18-further-reading`, `tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates (index/reference pages or sub-pages of an already-published tutorial).
2026-12-20: the `publish-posts` workflow (run 50557861924) published `docs/tutorials/13-tcpconnlat/README.md` to Medium (<https://medium.com/@yunwei356/ebpf-tutorial-by-example-13-statistics-of-tcp-connection-delay-with-libbpf-aac2a935ed41>, `2026-12-20T00:11:37Z`, story id aac2a935ed41) from `draft/media/2026-12-20/13-tcpconnlat/medium-upload.md`, so it is no longer a Medium gap. 20 candidate Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/14-tcpstates/README.md`); `18-further-reading`, `tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates (index/reference pages or sub-pages of an already-published tutorial).
2026-12-19: the `publish-posts` workflow (run 50416402422) published `docs/tutorials/12-profile/README.md` to Medium
(<https://medium.com/@yunwei356/ebpf-tutorial-by-example-12-using-ebpf-program-profile-for-performance-analysis-97ea55cf7fed>,
`2026-12-19T00:16:16Z`, story id 97ea55cf7fed) from `draft/media/2026-12-19/12-profile/medium-upload.md`, so it is no longer a Medium gap.
21 candidate Medium tutorial gaps remain (earliest in sequence: `docs/tutorials/13-tcpconnlat/README.md`); `18-further-reading`,
`tutorials/index.md`, `compatibility.md`, `38-btf-uprobe/test-verify` and `42-xdp-loadbalancer/connect.md` stay non-candidates
(index/reference pages or sub-pages of an already-published tutorial).
2026-12-18: the `publish-posts` workflow (run 50197515019) published `docs/tutorials/11-bootstrap/README.md` to Medium
(<https://medium.com/@yunwei356/ebpf-tutorial-by-example-11-develop-user-space-programs-with-libbpf-and-trace-exec-and-exit-24b869824e96>,
`2026-12-18T01:02:19Z`, story id 24b869824e96) from `draft/media/2026-12-18/11-bootstrap/medium-upload.md`, so it is no longer a Medium gap either.
The gap list was hidden by an earlier scope error: 12-13..12-17 declared the Medium candidates exhausted after counting `blog_posts_en` only, while
`check_media_ledger.py --show-missing --platform medium` lists 23 English tutorials with no Medium row, 22 of them already on DEV. 22 such gaps remain
(earliest in sequence: `docs/tutorials/12-profile/README.md`); `18-further-reading` is a directory index and stays unpublishable. Every remaining
`Medium copy was confirmed earlier` note below is unverified against the ledger and must not be trusted without a `platforms/medium.json` row.
2026-12-16: no executable task, so no coverage number above moves. Two facts about Medium changed: `/me/stories` renders the signed-out shell (`No stories in draft.`) rather than the Cloudflare interstitial recorded on 2026-12-13/12-14, so the editor-side follow-ups on the listed stories are gated on an operator login and not on a wall; and both 2026-12-13/12-14 stories now carry `link[rel=canonical]` = their own Medium URL, which turns their canonical follow-up into a ledger-field fill. A signed-out account read also enumerates 30 distinct story ids against 11 ledgered Medium rows, which is recorded as a mapping gap in `community-feedback.md`, not as a coverage change.
2026-12-12: the `publish-posts` workflow (run 48922040038) published `docs/tutorials/xpu/flamegraph/README.md` to DEV Community (<https://dev.to/yunwei37/ebpf-by-example-building-a-gpu-flamegraph-profiler-with-cupti-55ne>, `2026-12-12T04:06:53Z`, article id 5244715), so that English tutorial is no longer an uncovered DEV gap; the queue's earlier claim that the English-tutorial DEV mapping was already complete was wrong and is corrected. The remaining unmapped English tutorials are non-candidates: `18-further-reading` (index/reference page), `tutorials/index.md`, `compatibility.md` (reference pages) and `38-btf-uprobe/test-verify` / `42-xdp-loadbalancer/connect.md` (sub-pages of tutorials whose main page is already published). Zhihu stays blocked (23 tasks, no `z_c0` in the visible profile); Medium, Juejin, LinkedIn and X have 0 queued tasks and no session for account-side checks.
2026-12-04: the `publish-posts` workflow (run 47310741139) published `docs/tutorials/bpftrace-tutorial/README.md` to DEV
(<https://dev.to/yunwei37/the-bpftrace-one-liner-tutorial-552l>, `2026-12-04T09:53:41Z`, article id 5182707)
from `draft/media/2026-12-04/bpftrace-tutorial/devto.md`, so it is no longer a pending DEV source and the DEV gap list is now empty; Medium
still has no copy of this source, and Medium stays unpublishable while `MEDIUM_API_KEY` is absent and `/me/stories` is signed out.
The artifact is a byte-identical copy of the English sync source (17,511 bytes, same sha256) and the upstream
`bpf-developer-tutorial` copy is sha-identical, so this source needed no repair: 1 title H1 + 12 lesson H1s, 12 unlabeled fenced blocks,
0 images, 0 tables, no relative links, no fused paragraphs or punctuation defects. The published `body_markdown` (17,509 chars)
matches the artifact after the H1 strip character for character once DEV's mechanical `bpf` label on every unlabeled fence is applied
(minus DEV's trimmed trailing newline), and the visible page renders the exact title, 12 lesson H1s, 12 `pre` blocks, 0 images,
0 tables, 0 leaked fences, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the thirty-first
consecutive API syndication with that defect. It used the LA 2026-12-04 normal slot; the LA 12-01 catch-up gap stays pending because DEV
was the only eligible platform today. The public author API still returned 93 posts without the new id minutes after publication;
the per-article endpoint and the visible page serve it, so the listing lag reproduced again this run.

2026-12-03: the `publish-posts` workflow (run 47128898243) published `docs/tutorials/49-hid/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-fixing-broken-hid-devices-without-kernel-patches-2l9h>, `2026-12-03T14:38:24Z`, article id 5176707)
from `draft/media/2026-12-03/49-hid/devto.md`, so it is no longer a pending DEV source; Medium still has no copy of this source, and
Medium stays unpublishable while `MEDIUM_API_KEY` is absent and `/me/stories` is signed out.
The artifact is a byte-identical copy of the English sync source (17,067 bytes, same sha256) and so is the upstream
`bpf-developer-tutorial` copy, so this source needed no repair: 1 H1, 11 body H2, 3 H3, 14 fenced blocks (9 `c`, 3 `bash`,
1 unlabeled report-format block DEV relabels `plaintext`), 0 images, 0 tables, no relative links, no fused paragraphs or fence defects.
The published `body_markdown` matches the artifact after the H1 strip character for character once DEV's mechanical `plaintext`
relabel is applied, and the visible page renders the exact title, the same 11 body H2, 3 H3, 14 `pre` blocks, 0 images, 0 tables,
0 leaked fences, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the thirtieth consecutive
API syndication with that defect. It used the LA 2026-12-03 normal slot; the 2026-12-02 patrol did not run (the scheduled workflow
found an empty queue), so LA 2026-12-01 stays one open catch-up slot. The public author API returned 93 posts immediately after
publication with 5176707 first, and the rendered profile lists the copy, so the minute-scale listing lag did not reproduce this run.

2026-12-01: the `publish-posts` workflow (run 46542903603) published `docs/tutorials/40-mysql/README.md` to DEV
(<https://dev.to/yunwei37/using-ebpf-to-trace-mysql-queries-234k>, `2026-12-01T00:13:23Z`, article id 5155150)
from `draft/media/2026-12-01/40-mysql/devto.md`, so it is no longer a pending DEV source; Medium still has no copy of this source, and
Medium stays unpublishable while `MEDIUM_API_KEY` is absent and `/me/stories` is signed out.
The artifact is a byte-identical copy of the English sync source (6,872 bytes, same sha256) and so is the upstream
`bpf-developer-tutorial` copy, so this source needed no repair: 1 H1, 5 body H2, 4 H3, 3 labelled fenced blocks (1 `bt`, 1 `bash`,
1 `console`), 0 images, 0 tables, no relative links, no fused paragraphs or fence defects. The published `body_markdown` matches
the artifact after the H1 strip character for character apart from DEV's trimmed trailing newline (6,834 / 6,835 chars), and the
visible page renders the exact title, the same 5 body H2, 4 H3, 3 `pre` blocks (DEV relabels `bt` as `plaintext` and maps `bash`
to `shell`), 0 images, 0 tables, 0 leaked fences, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV
self, the twenty-ninth consecutive API syndication with that defect. It used the LA 2026-11-30 normal slot. The public author API
returned 92 posts immediately after publication, including this copy plus the 2026-11-30 and 2026-11-29 copies, and the rendered
`/yunwei37` profile listed 92 with this article first, so the minute-scale listing lag did not reproduce this run. Remaining unmapped
English tutorials for DEV: `49-hid`, `bpftrace-tutorial`.
2026-11-30: the `publish-posts` workflow (run 46327201635) published `docs/tutorials/37-uprobe-rust/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-practice-tracing-user-space-rust-applications-with-uprobe-4eom>, `2026-11-30T00:47:03Z`, article id 5147628)
from `draft/media/2026-11-30/37-uprobe-rust/devto.md`, so it is no longer a pending DEV source; Medium still has no copy of this source, and
Medium stays unpublishable while `MEDIUM_API_KEY` is absent and `/me/stories` is signed out.
The artifact changes two link targets only: `../30-sslsniff/README.md` becomes `https://eunomia.dev/tutorials/30-sslsniff/` and `../31-goroutine/README.md`
becomes `https://eunomia.dev/tutorials/31-goroutine/` (both 200); DEV renders those relative tutorial paths as dead links. Everything else matches the
English sync source, which carries no fence, punctuation or fused-paragraph defect and whose upstream `bpf-developer-tutorial` copy is diff-identical:
5 body H2, 0 H3, 9 labelled fenced blocks (2 `rust`, 7 `console`), 0 images, 0 tables. The published `body_markdown` matches the artifact after the H1
strip character for character (7,620 chars), and the visible page renders the exact title, the same 5 body H2, 0 H3, 0 H4, 9 `pre` blocks with their
language labels, 0 images, 0 tables, 0 leaked fences, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the
twenty-eighth consecutive API syndication with that defect. It used the LA 2026-11-29 normal slot. `.github/publisher/posts_queue.txt` is empty again
because the workflow pops each entry after a successful publish. The public author API returned 89 posts before and after publication without the new copy
(and without the 2026-11-29 copy) while both per-article endpoints and public pages served them, so the minute-scale listing lag reproduced again; the
rendered `/yunwei37` profile listed 90 posts with this article first. Remaining unmapped English tutorials for DEV: `40-mysql`, `49-hid`, `bpftrace-tutorial`.
2026-11-28: the `publish-posts` workflow (run 46088331081) published `docs/tutorials/28-detach/README.md` to DEV
(<https://dev.to/yunwei37/running-ebpf-after-application-exits-the-lifecycle-of-ebpf-programs-fhk>, `2026-11-28T00:31:40Z`, article id 5135832)
from `draft/media/2026-11-28/28-detach/devto.md`, so it is no longer a pending DEV source; Medium had no copy of this source until the 2026-12-29 patrol published one, and
Medium was unpublishable for the same reason on every earlier run: `MEDIUM_API_KEY` is absent locally, so the secret-backed `publish-posts` workflow is the only channel (it worked on 2026-12-29; `/me/stories` is still signed out and the public HTML page stays behind the Cloudflare gate).
The artifact is a byte-identical copy of the English sync source (9,248 bytes, same sha256) and so is the upstream
`bpf-developer-tutorial` copy, so this source needed no repair: 1 H1, 4 body H2, 1 H3, 2 H4, 12 labelled fences (1 `c`, 5 `bash`),
0 images, 0 tables, 0 relative links. The published `body_markdown` matches the artifact after the H1 strip character for character
(9,175 chars), and the visible page renders the exact title, 4 body H2, 1 H3, 2 H4, 6 `pre` blocks with their language labels,
0 images, 0 tables, 0 leaked fences, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the
twenty-sixth consecutive API syndication with that defect. It used the LA 2026-11-27 normal slot. `.github/publisher/posts_queue.txt`
is empty again because the workflow pops each entry after a successful publish; the author listing still returned 88 posts without
the new copy after publication, while its per-article endpoint and public page served it, so the listing lag reproduced again.
2026-11-29: the `publish-posts` workflow (run 46205657557) published `docs/tutorials/29-sockops/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-development-practices-accelerating-network-request-forwarding-with-sockops-3o09>, `2026-11-29T00:17:40Z`, article id 5141742)
from `draft/media/2026-11-29/29-sockops/devto.md`, so it is no longer a pending DEV source; Medium had no copy of this source until
2026-12-30, when the `publish-posts` workflow published story `72c96c0c6093` from `draft/media/2026-12-30/29-sockops/medium-upload.md` (see the 2026-12-30 entry below).
The artifact changes only the `merbridge.png` relative image link to `https://eunomia.dev/_content-assets/docs/tutorials/29-sockops/merbridge.png`
(200, `image/png`, the same asset the live page serves); the rest matches the English sync source, which unlike tutorials 4/8/11/13/14/15/17/19/22/24
carries no fence or punctuation defect: 13 labelled fenced blocks (3 `c`, 5 `shell`, 3 `console`, 2 `sh`), 0 tables, 1 image,
no duplicated paragraph, and code that matches `README.zh.md` apart from indentation and translated shell comments. The published
`body_markdown` matches the artifact after the H1 strip character for character (15,045 chars), and the visible page renders the exact
title, 3 body H2, 5 H3, 0 H4, 13 `pre` blocks with their language labels, the loaded diagram, 0 tables, 0 leaked fences, 4 tags,
0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the twenty-seventh consecutive API syndication with that
defect. It used the LA 2026-11-28 normal slot. `.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry
after a successful publish; the author listing still returned 89 posts without the new copy after publication, while its per-article
endpoint and public page served it, so the listing lag reproduced again.
2026-11-27: the `publish-posts` workflow (run 45915263748) published `docs/tutorials/24-hide/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-practical-tutorial-hiding-process-or-file-information-2f6n>, `2026-11-27T00:14:08Z`, article id 5128109)
from `draft/media/2026-11-27/24-hide/devto.md`, so it is no longer a pending DEV source; the Medium copy was recorded as missing at the time and
was published on 2026-12-28 (see the 2026-12-28 paragraph), so this source is now covered on both English platforms.
The artifact repairs two defects of the English sync source that the Chinese source does not have: `README.md:368` repeats
`and then print the corresponding message.` as its own paragraph after the paragraph already ending with it (`README.zh.md:364`
has it once), and `:384` writes the repository link as `https: [//github.com/...`, which the live site renders as
`Full source code: https: //github.com/...` (`README.zh.md:380` keeps the clean `<https://...>` form); the upstream copy of this
file matches the local English source byte for byte (21,738 bytes), so both defects belong upstream. The rest of the post is a
byte-identical copy: 14 labelled code blocks (9 `c`, 1 `bash`, 1 `sh`, 3 `console`), 0 images, 0 tables, 0 relative links. The
published `body_markdown` matches the artifact after the H1 strip character for character (21,551 chars), and the visible page
renders the exact title, 4 body H2, 1 H3, 14 `pre` blocks with their language labels, 0 images, 0 tables, 0 leaked fences,
4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the twenty-fifth consecutive API
syndication with that defect. It used the LA 2026-11-26 normal slot. `.github/publisher/posts_queue.txt` is empty again
because the workflow pops each entry after a successful publish; the public author listing had already caught up by the check
(88 posts including the new copy and the previous day's), so no listing lag reproduced this time.
2026-11-26: the `publish-posts` workflow (run 45729677157) published `docs/tutorials/22-android/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-using-ebpf-programs-on-android-cj2>, `2026-11-26T00:34:36Z`, article id 5120170)
from `draft/media/2026-11-26/22-android/devto.md`, so it is no longer a pending DEV source. Its Medium copy was NOT confirmed earlier — that sentence was wrong and is corrected by the 2026-12-27 entry above, which published it (story id `45aafc85f19f`).
The artifact repairs one defect of the English sync source that the Chinese source does not have: `README.md:44` fuses two list
rows as `... /data/eadb/deb.tar.gz`+ `rm -r /data/local/tmp/assets`, so the `rm` row never became its own bullet
(`README.zh.md:42-43` keeps both separate); the upstream copy of this file also matches it byte for byte. The published
`body_markdown` matches the artifact after the H1 strip character for character (12,595 chars), and the visible page renders
the exact title, 7 body H2, 1 H3, 2 H4, 4 `console` code blocks with language labels kept, the repaired `rm -r` row as its own
list item, 0 leaked fences, 0 images, 0 tables, 4 tags, 0 reactions, 0 comments and the complete ending. The three `[^...]`
footnote markers stay literal exactly as the live site renders them. Canonical is still DEV self, the twenty-fourth consecutive
API syndication with that defect. It used the LA 2026-11-25 normal slot. `.github/publisher/posts_queue.txt` is empty again
because the workflow pops each entry after a successful publish; the public author listing returned 86 posts without the new
copy while its per-article endpoint and public page served it, and the signed-out profile page reported 87 posts.
2026-11-25: the `publish-posts` workflow (run 45516590397) published `docs/tutorials/20-tc/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-20-tc-traffic-control-224e>, `2026-11-25T00:24:40Z`, article id 5112060)
from `draft/media/2026-11-25/20-tc/devto.md`, so it is no longer a pending DEV source. The claim added here that its Medium copy "was confirmed in 2023" had no support anywhere and is corrected: `platforms/medium.json` holds zero occurrences of `20-tc` or `traffic control` in any form, `git log -S 20-tc` on that file is empty, no repository file carries a tutorial-20 Medium URL, and the account feed back to 2026-11-03 lists no such title — the same unsupported-"2023" claim class already corrected for tutorials 13, 14 and 19. The source was published to Medium on 2026-12-25 (see above).
The artifact is a byte-identical copy of the source (6,238 bytes, same sha256): this English source has no fence or punctuation
defect, no image, no table and no relative link, and all six fences carry `c`/`console`/`shell` labels, so nothing needed
repair. The published `body_markdown` matches the artifact after the H1 strip character for character (6,185 chars), and the
visible page renders the exact title, 5 body H2, 0 H3, 6 code blocks (`c` x2, `console` x3, `shell` x1), 0 leaked fences,
0 images, 0 tables, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the twenty-third
consecutive API syndication with that defect. It used the LA 2026-11-24 normal slot. `.github/publisher/posts_queue.txt` is
empty again because the workflow pops each entry after a successful publish; the public author listing returned 84 posts
without the new copy while its per-article endpoint and public page served it.
2026-11-24: the `publish-posts` workflow (run 45320596815) published `docs/tutorials/19-lsm-connect/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-19-security-detection-and-defense-using-lsm-321l>, `2026-11-24T03:36:01Z`,
article id 5104605) from `draft/media/2026-11-24/19-lsm-connect/devto.md`, so it is no longer a pending DEV source; its Medium
copy was described as confirmed since 2023, which had no ledger support - the Medium copy is the 2026-12-24 publication recorded above (story id `7010592f5b40`), which is also why `README.md:154` stayed unfixed in English until this copy. The artifact repairs one defect of the English sync source that the Chinese source does not
have: `README.md:154` ends the trace log with `16843009".` plus an inline fence, which closed the `console` block early and pushed
both `wget-7061` rows into prose (`README.zh.md:153-156` is clean). The published `body_markdown` matches the artifact after the
H1 strip character for character (8,000 chars), and the visible page renders the exact title, 7 body H2, 0 H3, 9 code blocks
(`console` x6, `conf` x1, `c` x1, `shell` x1), 0 leaked fences, the repaired trace block with both `wget` rows inside it, 0 images,
0 tables, 4 tags, 0 reactions, 0 comments and the complete ending. Canonical is still DEV self, the twenty-second consecutive API
syndication with that defect. It used the LA 2026-11-23 normal slot. `.github/publisher/posts_queue.txt` is empty again because
the workflow pops each entry after a successful publish.
2026-11-23: the `publish-posts` workflow (run 45087813444) published `docs/tutorials/17-biopattern/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-17-count-randomsequential-disk-io-11e7>, `2026-11-23T00:17:04Z`,
article id 5096382) from `draft/media/2026-11-23/17-biopattern/devto.md`, so it is no longer a pending DEV source; its
Medium copy was described as confirmed since 2023, which was wrong - no Medium ledger row, no `published.md` Medium row and no
account-enumeration hit support it; the Medium copy is in fact the 2026-12-23 publication recorded above (story id `11f3ad3dbda6`); 2026-12-18 published tutorial `11-bootstrap`, not this one. The artifact repairs four defects of the English sync source that the Chinese
source does not have: `README.md:145` terminates the `counters` map snippet with `.` instead of `;`, `:206` repeats `This
change may cause compatibility issues with eBPF programs on different versions of the kernel.` twice in one paragraph,
`:202-204` drop three of the four `Statistics update` sub-bullets back to the parent list level, and seven lines
(`:195`, `:197`, `:203`, `:226`, `:263`, `:265`, `:322`) close their inline code spans after the parenthesis instead of
before it, so `(filter_dev` and `true )` render as literal backticks. The published `body_markdown` matches the artifact
after the H1 strip apart from DEV's trailing-newline trim (16,768 vs 16,769 chars), and the visible page renders the exact
title, 4 body H2, 1 H3, 11 code blocks (`shell` x2, `c` x8, `console` x1), 0 images, 0 tables, 4 tags, 0 reactions,
0 comments and the complete ending. Canonical is still DEV self, the twenty-first consecutive API syndication with that
defect. It used the LA 2026-11-22 normal slot. `.github/publisher/posts_queue.txt` is empty again because the workflow
pops each entry after a successful publish.
2026-11-22: the `publish-posts` workflow (run 44965605572) published `docs/tutorials/15-javagc/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-15-capturing-user-space-java-gc-duration-using-usdt-4fd4>, `2026-11-22T00:14:19Z`,
article id 5090916) from `draft/media/2026-11-22/15-javagc/devto.md`, so it is no longer a pending DEV source; its Medium
copy has been confirmed since 2023. The artifact repairs four defects of the English sync source that the Chinese source does
not have: `README.md:47` fuses `solve the problem.` with `In Linux, USDT ...`, `:105` drops the `;` on the `perf_map`
`BPF_MAP_TYPE_PERF_EVENT_ARRAY` definition, `:185` fuses `respectively.` with `Finally, we have a LICENSE array ...`, and
`:317` loses the `## Summary` heading and renders `Summary.Through this introductory eBPF tutorial ...`. The published
`body_markdown` matches the artifact after the H1 strip character for character (16,143 chars), and the visible page renders
the exact title, 6 body H2, 3 H3, 10 code blocks (`shell` x5, `c` x4, `console` x1), 0 images, 0 tables, 4 tags, 0 reactions,
0 comments and the complete ending; all six outbound targets answer 200. Canonical is still DEV self, the twentieth
consecutive API syndication with that defect.
2026-11-21: the `publish-posts` workflow (run 44843640872) published `docs/tutorials/14-tcpstates/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-14-recording-tcp-connection-status-and-tcp-rtt-4ggl>, `2026-11-21T00:25:03Z`,
article id 5084990) from `draft/media/2026-11-21/14-tcpstates/devto.md`, so it is no longer a pending DEV source; the note that its Medium
copy had been confirmed since 2023 had no ledger support and is corrected - the Medium copy was published
on 2026-12-21 (`d9d3e3f9315f`, run 50698692371) from `draft/media/2026-12-21/14-tcpstates/medium-upload.md`.
The artifact repairs six defects of the English sync source that the Chinese source does not
have: `README.md:49-50` fuses the `dports` map behind an inline fence (the `c` block closes early and `dports` renders as
prose), `:176` opens a paragraph with a stray closing backtick, `:252` fuses the standalone `Instructions:` heading onto the
previous sentence, `:303-304` wrap two `tcpstates` output rows in stray quotes, `:351-352` end the `ecli` help block with
`framework".` and fuse `See https://github.com/eunomia-bpf/eunomia-bpf …` onto the closing fence, and `:387` fuses the
`256 -> 511` and `512 -> 1023` histogram rows. The published `body_markdown` matches the artifact after the H1 strip
character for character (21,856 chars), and the visible page renders the exact title, 5 body H2, 4 H3, 9 code blocks
(`shell` x2, `c` x4, `console` x3), 0 leaked fences, 0 images, 0 tables and the complete ending, with 0 reactions and
0 comments; all five outbound targets and the tail link answer 200. Canonical is still DEV self, the nineteenth consecutive
API syndication with that defect. It used the LA 2026-11-20 normal slot. `.github/publisher/posts_queue.txt` is empty
again because the workflow pops each entry after a successful publish.
2026-11-20: the `publish-posts` workflow (run 44644797186) published `docs/tutorials/13-tcpconnlat/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-13-statistics-of-tcp-connection-delay-with-libbpf-45kc>, `2026-11-20T00:18:40Z`,
article id 5077727) from `draft/media/2026-11-20/13-tcpconnlat/devto.md`, so it is no longer a pending DEV source; its Medium copy was published only on 2026-12-20 (see the note above); the earlier "confirmed since 2023" claim had no ledger row and is corrected. The artifact repairs four things the Chinese source does not need: the relative
`tcpconnlat1.png` becomes the 200-answering `_content-assets` URL, `README.md:209` opens the kernel comment as `/*".`
(artifact `/**`), `:544` fuses the build output into `.bpf.o".GEN-SKEL` (artifact splits it), and `:573` links the stale
`/tutorials/13-tcpconnect` slug (artifact `/tutorials/13-tcpconnlat`). The published `body_markdown` matches the artifact after
the H1 strip character for character (24,645 chars), and the visible page renders the exact title, 5 body H2, 3 H3, 10 code
blocks with the `c`/`console` labels preserved, 0 leaked fences, 1 loaded image, 0 tables and the complete ending, with 0
reactions and 0 comments; all five external link targets answer 200. Canonical is still DEV self, the eighteenth consecutive
API syndication with that defect. It used the LA 2026-11-19 normal slot. `.github/publisher/posts_queue.txt` is empty again
because the workflow pops each entry after a successful publish, and this time the public author API listed 80 posts
including the new one, so the multi-minute listing lag of 2026-11-17..19 did not reproduce.
2026-11-19: the `publish-posts` workflow (run 44429067976) published `docs/tutorials/12-profile/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-12-using-ebpf-program-profile-for-performance-analysis-4im2>, `2026-11-19T00:27:07Z`,
article id 5069111) from `draft/media/2026-11-19/12-profile/devto.md`, so it is no longer a pending DEV source; its
Medium copy was published only on 2026-12-19 (see the note above); the earlier "confirmed since 2023" claim had no ledger row and is corrected. The artifact is a byte-identical copy of the source (18,575 bytes,
sha256): this English source has no fence defect, no relative link, no image and no table, so unlike tutorials 4, 8
and 11 nothing needed repair. The published `body_markdown` matches the artifact after the H1 strip character for
character (18,490 chars), and the visible page renders the exact title, 2 body H2, 3 H3, 15 code blocks with the
`c`/`console`/`rust` labels preserved, 0 leaked fences, 0 images, 0 tables and the complete ending, with 0 reactions
and 0 comments; all five external link targets answer 200. Canonical is still DEV self, the seventeenth consecutive
API syndication with that defect. It used the LA 2026-11-18 normal slot. `.github/publisher/posts_queue.txt` is
empty again because the workflow pops each entry after a successful publish, and the public author API still listed
79 posts minutes after publication without 5069111, so the listing remains unusable as publish evidence.
2026-11-18: the `publish-posts` workflow (run 44210208198) published `docs/tutorials/11-bootstrap/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-11-develop-user-space-programs-with-libbpf-and-trace-exec-and-exit-2mci>, `2026-11-18T00:44:18Z`,
article id 5060707) from `draft/media/2026-11-18/11-bootstrap/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed since 2023. The artifact repairs three defects of the English sync source that the Chinese
source does not have: `README.md:125` fuses `if (start_ts)` with its body, `:269` closes the `c` fence inline on a code
line (which swallowed the next nine lines and the `bootstrap.h` block into prose), and `:617` ends the `Compile and Run`
output with `(0ms)".`; the artifact splits the `if`, deletes the inline fence so the block count returns to the source's
19, and drops the stray `".`. The published `body_markdown` matches the artifact after the H1 strip character for
character (22,532 chars), and the visible page renders the exact title, 7 body H2, 2 H3, 19 code blocks with every fence
language preserved (16 `c`, 2 `shell`, 1 `console`), 0 leaked fences and the complete ending, with 0 reactions and
0 comments. Canonical is still DEV self, the sixteenth consecutive API syndication with that defect. It used the LA
2026-11-17 normal slot. `.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry after a
successful publish, and the public author API still listed 77 posts minutes after publication, so the listing remains
unusable as publish evidence.
2026-11-17: the `publish-posts` workflow (run 43986441112) published `docs/tutorials/8-exitsnoop/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-8-monitoring-process-exit-events-output-with-ring-buffer-5ea2>, `2026-11-17T00:38:36Z`,
article id 5052614) from `draft/media/2026-11-17/8-exitsnoop/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed since 2023. The artifact deviates from the source in one line: the source's `Run:` console
header ends with `COMM".` and the artifact drops the stray `".` (the Chinese source has the clean header). The published
`body_markdown` matches the artifact after the H1 strip character for character (6,901 chars), and the visible page renders
the exact title, 4 body H2, 1 H3, 5 code blocks with every fence label preserved, the complete ending, 0 reactions and
0 comments. Canonical is still DEV self, the fifteenth consecutive API syndication with that defect. It used the LA
2026-11-16 normal slot. `.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry after a
successful publish. The same run waited 21 minutes for a runner (bpftime held 39-40 queued runs), and the public author
API still listed 77 posts 20 minutes after publication, so the listing is again not usable as publish evidence.
2026-11-16: the `publish-posts` workflow (run 43781972664) published `docs/tutorials/7-execsnoop/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-7-capturing-process-execution-output-with-perf-event-array-5d6c>, `2026-11-16T00:43:45Z`,
article id 5044058) from `draft/media/2026-11-16/7-execsnoop/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed since 2023. The artifact is a byte-identical copy of the source (same sha256). The published
`body_markdown` matches the artifact after the H1 strip character for character (5,013 chars), and the visible page renders
the exact title, 3 body H2, 6 code blocks with all three fence languages preserved, and the complete ending with 0 reactions
and 0 comments. Canonical is still DEV self, the fourteenth consecutive API syndication with that defect. It used the LA
2026-11-15 normal slot. `.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry after a
successful publish. Same run's listing check also found the duplicate CUDA tutorial copy (`2523222`, 2025-05-25) that
predates the ledgered `3135152`; both are public and the newer one stays the recorded mapping.
2026-11-15: the `publish-posts` workflow (run 43657764558) published `docs/tutorials/6-sigsnoop/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-6-capturing-signal-sending-and-store-state-with-hash-maps-12h9>, `2026-11-15T00:21:37Z`,
article id 5038589) from `draft/media/2026-11-15/6-sigsnoop/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed since 2023. The artifact is a byte-identical copy of the source. The published
`body_markdown` matches the artifact after the H1 strip character for character (4,807 chars), and the visible page
renders the exact title, 2 body H2, 5 code blocks and the complete ending with 0 reactions and 0 comments. Canonical
is still DEV self, the thirteenth consecutive API syndication with that defect. It used the LA 2026-11-14 normal slot.
`.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry after a successful publish.

2026-11-14: the `publish-posts` workflow (run 43568653176) published `docs/tutorials/4-opensnoop/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-4-capturing-opening-files-and-filter-with-global-variables-39bh>, `2026-11-14T07:02:12Z`,
article id 5034069) from `draft/media/2026-11-14/4-opensnoop/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed since 2023. The artifact changes one hunk of the source: lines 107-109 fuse the `trace_pipe`
command with its first output line through a stray `".\`, so the artifact restores the three correct lines. The published
`body_markdown` matches the artifact after the H1 strip character for character (8,100 chars), and the visible page renders
the exact title, 3 body H2, 6 code blocks, and the complete ending with 0 reactions and 0 comments. Canonical is still DEV
self, the twelfth consecutive API syndication with that defect. It used the LA 2026-11-13 normal slot. The dispatch waited
~6 h in the org-wide `ubuntu-latest` runner backlog and started 7 minutes after `publish-posts.yml` was pinned to
`ubuntu-24.04`; `.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry after a successful
publish.

2026-11-13: the `publish-posts` workflow (run 43335255543) published `docs/tutorials/3-fentry-unlink/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-3-monitoring-unlink-system-calls-with-fentry-k28>, `2026-11-13T00:13:10Z`,
article id 5026194) from `draft/media/2026-11-13/3-fentry-unlink/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed as `cb6a374da48b` since 2023. The artifact copies the source except for one body link: the
source's `../2-kprobe-unlink/README.md` becomes `https://eunomia.dev/tutorials/2-kprobe-unlink/` so DEV does not render a
dead relative path. The published `body_markdown` matches the artifact after the H1 strip character for character (6,678
chars), and the visible page renders the exact title, 3 body H2, 1 H3, 9 code blocks, and the complete ending with 0
reactions and 0 comments. It used the LA 2026-11-12 normal slot. A manual dispatch was needed because the scheduled run has
no queue entry and does not invent one. `.github/publisher/posts_queue.txt` is empty again because the workflow pops each
entry after a successful publish.

2026-11-12: the `publish-posts` workflow (run 43126676054) published `docs/tutorials/2-kprobe-unlink/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-2-monitoring-unlink-system-calls-with-kprobe-259l>, `2026-11-12T00:21:38Z`,
article id 5019807) from a byte-identical copy at `draft/media/2026-11-12/2-kprobe-unlink/devto.md`, so it is no longer a
pending DEV source; its Medium copy was already confirmed as `bbdd8c020dbb` in 2023. The published `body_markdown` matches the
artifact body after the H1 strip character for character, and the visible page renders the exact title, 3 body H2, 8 code
blocks, the 10-item list, and the complete ending with 0 reactions and 0 comments. It used the LA 2026-11-11 normal slot. A
manual dispatch was needed because the scheduled run has no queue entry and does not invent one. `.github/publisher/posts_queue.txt`
is empty again because the workflow pops each entry after a successful publish.

2026-11-11: the `publish-posts` workflow (run 42929758642) published `docs/tutorials/1-helloworld/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-1-hello-world-framework-and-development-2kmb>, `2026-11-11T00:17:57Z`,
article id 5013503) from `draft/media/2026-11-11/1-helloworld/devto.md`, so it is no longer a pending DEV source; its
Medium copy has been confirmed as `33d4220022a4` since 2026-08. The artifact differs from the source only where the source
(and upstream `bpf-developer-tutorial`) joins the "Github Packages." bullet and the following "GitHub Actions" bullet on
one line; the artifact splits them so DEV renders two items. It used the LA 2026-11-10 normal slot. A manual dispatch was
needed because the scheduled run has no queue entry and does not invent one. `.github/publisher/posts_queue.txt` is empty
again because the workflow pops each entry after a successful publish.

2026-11-10: the `publish-posts` workflow (run 42732728828) published `docs/tutorials/0-introduce/README.md` to DEV
(<https://dev.to/yunwei37/ebpf-tutorial-by-example-0-introduction-to-core-concepts-and-tools-1j0f>, `2026-11-10T01:01:58Z`)
from `draft/media/2026-11-10/0-introduce/devto.md`, the source byte-for-byte apart from the source's stray closing `".` at the
end of its last sentence, so it is no longer a pending DEV source. It used the LA 2026-11-09 normal slot. The first
workflow trigger read an empty queue because the queue entry had only been committed locally; the queue and artifact were
pushed, then the run published. `.github/publisher/posts_queue.txt` is empty again because the workflow pops each entry
after a successful publish. The same check also confirmed three older tutorial DEV copies (cgroup, BPF Token, BPF dynamic
pointers) that had been live since 2026-02/03 but were missing from every ledger.

2026-11-09: the `publish-posts` workflow published `docs/blog/posts/claude-code-analysis.md` to DEV
(<https://dev.to/yunwei37/reverse-engineering-claude-codes-ssl-traffic-with-ebpf-5bod>, `2026-11-09T01:04:06Z`)
from a byte-identical copy at `draft/media/2026-11-09/claude-code-analysis/devto.md`, so it is no longer a
pending DEV source; its Medium copy was already confirmed as `1dde03bcc7ef`. The run used the LA 2026-11-08
normal slot, entered in `draft/plan/publishing-queue.zh.md`. `.github/publisher/posts_queue.txt` is empty again
because the workflow pops each entry after a successful publish.

2026-11-08: the `publish-posts` workflow published `docs/blog/posts/ai-lean-proof-checking-cost.md`
to DEV (<https://dev.to/yunwei37/ai-now-writes-lean-proofs-faster-than-lean-can-check-them-51mh>,
`2026-11-08T01:00:47Z`) from `draft/media/2026-11-08/ai-lean-proof-checking-cost/devto.md`, which differs from
the source only in two absolute-URL rewrites, so it is no longer a pending DEV source; its Medium copy was published on 2026-12-13
(<https://medium.com/@yunwei356/ai-now-writes-lean-proofs-faster-than-lean-can-check-them-7c5f45691ebd>,
`medium-7c5f45691ebd`), so neither platform copy of this source is pending; that run used the LA 2026-12-12
normal slot. The 2026-11-07 run itself used the LA 2026-11-07 normal slot.

2026-11-07: the `publish-posts` workflow published `docs/blog/posts/actplane.md` to DEV
(<https://dev.to/yunwei37/actplane-pushing-agent-harness-enforcement-down-to-kernel-ebpf-2doh>, `2026-11-07T01:31:46Z`)
from a byte-identical copy at `draft/media/2026-11-07/actplane/devto.md`, so it is no longer a pending DEV source;
its Medium copy was already confirmed as `8077f9164a34`. The run used the LA 2026-11-07 normal slot, entered in
`draft/plan/publishing-queue.zh.md`. `.github/publisher/posts_queue.txt` is empty again because the workflow pops
each entry after a successful publish.

2026-11-06: the `publish-posts` workflow published `docs/blog/posts/schedcp-agentic-os.md`
to DEV (<https://dev.to/yunwei37/can-an-ai-agent-tune-the-linux-scheduler-inside-schedcp-and-sched-agent-4cj0>,
`2026-11-06T10:44:00Z`) from `draft/media/2026-11-06/schedcp-agentic-os/devto.md`, so it is no longer a
pending DEV source; its Medium copy was published on 2026-12-14T00:09:04Z
(<https://medium.com/@yunwei356/can-an-ai-agent-tune-the-linux-scheduler-inside-schedcp-and-sched-agent-0f0a7e11dd73>,
`medium-0f0a7e11dd73`), so neither platform copy of this source is pending; the Medium run used the
LA 2026-12-13 normal slot, entered in `draft/plan/publishing-queue.zh.md`. The DEV run above used the
LA 2026-11-06 normal slot.

2026-11-04: the scheduled `publish-posts` workflow published `docs/blog/posts/gthulhu-vllm-cpu-pressure.md`
to DEV (<https://dev.to/yunwei37/when-does-cpu-scheduling-help-ai-inference-5did>, `2026-11-05T01:39:39Z`),
so it is no longer a pending DEV source; its Medium copy was published 2026-10-31 and re-verified as the
9-H2 source body. No new queue task was created: the entry that authorized this run was inserted for
LA 2026-11-04 in `draft/plan/publishing-queue.zh.md` and is now checked off.

## Current Publisher Queue

The machine ledger currently reports 41 unmatched Chinese sources on Zhihu and
31 on Juejin (78/109 mapped). These raw counts include paused material,
non-standalone index or reference pages, and duplicate source representations.
The ordered platform actions that remain suitable candidates are maintained
one-by-one in `draft/plan/publishing-queue.zh.md`; 29 tasks remain (6 newly
queued ModelOS tasks at the top for DEV, Medium, Juejin, Zhihu, X, and LinkedIn,
plus 23 platform-blocked Zhihu backlog tasks). The latest checked
`.github/publisher/posts_queue.txt` is empty; the backfill
continues with one item per day after queued flagship posts. Each checkbox is one platform task. The normal target is one
publication per day; documented catch-up slots may add another platform, never
a second post on the same platform that day unless it redeems a catch-up gap.

The LinkedIn link shares for tutorials 50 through 54 are complete. There are no
remaining LinkedIn queue tasks. SchedCP, AgentCgroup, CPU noise, Weekly Analysis
reports, and content with confirmed LinkedIn publication records are not
included in this LinkedIn batch.

Medium and DEV have completed the queued BPFix, tutorials 50 through 54,
AgentCgroup, CPU noise, Agent Sandbox, ACRFence, and Runtime Security articles,
the 2026-11-08 DEV copy of the Lean proof-checking post, and the 2026-11-10 DEV
copy of tutorial 0 (the first of the historical tutorial backfill on that platform). Neither platform
has an unfinished queue task. Raw unmatched-source counts do
not authorize additional publication. Medium tutorial 53's flattened
Requirements table was repaired in place on 2026-08-30; no duplicate was created.

## Additional Platform Status

| Platform | Confirmed published | Not published / unresolved | Next action |
| --- | --- | --- | --- |
| X / Twitter | Ten self-authored posts are confirmed on `@yunwei37`; see `published.md`. The newest is <https://x.com/yunwei37/status/2122011756633665955> (2026-11-15T17:00:02Z), sharing `docs/blog/posts/bpf-gpu-server.md` with an eunomia.dev card that resolves to the 2026-10-17 blog route | The configured/planned `@eaborai` account currently showed `此账号不存在`; no full X archive export was done; the 2026-11-16 pass read only the first profile screen plus one status page, so the 2026-08-02 through 2026-11-14 stretch remains unenumerated | Replace or verify `@eaborai` in planning/metadata; paginate/export `@yunwei37` before declaring full X history complete |
| LinkedIn | Normal visible browser checks confirmed the `Yusheng Zheng` / `yunwei37` profile and tutorial 50-54 shares; see `platforms/linkedin.json` | Machine ledger maps 11/124 English sources; no unfinished LinkedIn queue task | Monitor existing posts; unmatched sources are not automatic publication tasks |
| Zhihu | Normal visible browser checks confirmed the fsession tutorial publication on 2026-08-14; machine ledger maps 68/109 Chinese sources | 41 configured Chinese sources remain unmatched; the visible profile was rechecked on 2026-09-23 and `/creator` still redirects to `/signin`, with no `z_c0` auth cookie, so the session is not signed in | Resume the first queued AgentCgroup task after a visible Zhihu session is signed in; recheck the title before submission |
| Juejin | xpu/npu-kernel-driver at <https://juejin.cn/post/7698947426490318888> (2026-10-21) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-21 normal slot with no catch-up gap redeemed, alongside xpu/gpu-kernel-driver at <https://juejin.cn/post/7698552541928554511> (2026-10-20) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-20 normal slot with no catch-up gap redeemed, alongside xpu/flamegraph at <https://juejin.cn/post/7698287001586040872> (2026-10-19) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-19 normal slot with no catch-up gap redeemed, alongside struct_ops at <https://juejin.cn/post/7697622920013709347> (2026-10-18) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-18 normal slot with no catch-up gap redeemed, alongside dynptr at <https://juejin.cn/post/7697186290753159202> (2026-10-17) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-17 normal slot with no catch-up gap redeemed, alongside bpf_wq at <https://juejin.cn/post/7697094073967116323> (2026-10-16) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-16 normal slot with no catch-up gap redeemed, alongside bpf_token at <https://juejin.cn/post/7696759034846445583> (2026-10-15) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-15 normal slot with no catch-up gap redeemed, alongside bpf_iters at <https://juejin.cn/post/7696384745624141824> (2026-10-14) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-14 normal slot with no catch-up gap redeemed, alongside bpf_arena at <https://juejin.cn/post/7695977967902933026> (2026-10-13) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-13 normal slot with no catch-up gap redeemed, alongside cgroup-tutorial at <https://juejin.cn/post/7695667191396040738> (2026-10-12) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-12 normal slot with no catch-up gap redeemed, alongside bpftrace-tutorial at <https://juejin.cn/post/7695068144415244323> (2026-10-11) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-11 normal slot with no catch-up gap redeemed, alongside 1-helloworld at <https://juejin.cn/post/7694934986782064649> (2026-10-10) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-10 normal slot with no catch-up gap redeemed, alongside 17-biopattern at <https://juejin.cn/post/7694534084639195174> (2026-10-09) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-09 normal slot with no catch-up gap redeemed, alongside 19-lsm-connect at <https://juejin.cn/post/7694131662616428571> (2026-10-08) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-08 normal slot with no catch-up gap redeemed, alongside 20-tc at <https://juejin.cn/post/7693579496968831022> (2026-10-07) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-07 normal slot with no catch-up gap redeemed, alongside 21-xdp at <https://juejin.cn/post/7693018382872330278> (2026-10-06) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-06 normal slot with no catch-up gap redeemed, alongside 22-android at <https://juejin.cn/post/7692860578532933642> (2026-10-05) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-05 normal slot with no catch-up gap redeemed, alongside 29-sockops at <https://juejin.cn/post/7691585964054003758> (2026-10-02) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-02 normal slot with no catch-up gap redeemed, alongside 28-detach at <https://juejin.cn/post/7691345821565141019> (2026-10-02) is confirmed public with full public-page QA, published through the visible editor as the second publication of the LA 2026-10-02 slot, redeeming the 2026-09-03 catch-up gap, alongside 27-replace at <https://juejin.cn/post/7691510191482519603> (2026-10-02) is confirmed public with full public-page QA, published through the visible editor as the third publication of the LA 2026-10-02 slot, redeeming the 2026-09-16 catch-up gap and leaving no outstanding catch-up gaps, alongside 26-sudo at <https://juejin.cn/post/7692143474695012402> (2026-10-03) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-03 normal slot with no catch-up gap redeemed, alongside 24-hide at <https://juejin.cn/post/7692741078310912027> (2026-10-04) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-04 normal slot with no catch-up gap redeemed, alongside 31-goroutine at <https://juejin.cn/post/7691326130511167526> (2026-10-01) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-10-01 normal slot with no catch-up gap redeemed, alongside 32-wallclock-profiler at <https://juejin.cn/post/7691151105851066391> (2026-09-30) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-30 normal slot with no catch-up gap redeemed, alongside 33-funclatency at <https://juejin.cn/post/7691081437695482937> (2026-09-29) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-29 normal slot with no catch-up gap redeemed, alongside 34-syscall at <https://juejin.cn/post/7690979496298637338> (2026-09-28) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-28 normal slot with no catch-up gap redeemed, alongside 35-user-ringbuf at <https://juejin.cn/post/7690813678851970571> (2026-09-27) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-27 normal slot with no catch-up gap redeemed, alongside 37-uprobe-rust at <https://juejin.cn/post/7690645355813357078> (2026-09-26) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-26 normal slot with no catch-up gap redeemed, alongside 38-btf-uprobe at <https://juejin.cn/post/7689852222630122548> (2026-09-25) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-25 normal slot with no catch-up gap redeemed, alongside 40-mysql at <https://juejin.cn/post/7691185608911134758> (2026-09-24) is confirmed public with full public-page QA, published through the visible editor as a gap-funded extra task on the LA 2026-09-24 slot, alongside 41-xdp-tcpdump at <https://juejin.cn/post/7691124509454822408> (2026-09-24) is confirmed public with full public-page QA, published through the visible editor using the LA 2026-09-24 normal slot, alongside 39-nginx at <https://juejin.cn/post/7691334193581959952> (2026-09-24) is confirmed public with full public-page QA, published through the visible editor on the LA 2026-09-24 slot ahead of its targeted LA 2026-09-25 normal slot, alongside 36-kfunc at <https://juejin.cn/post/7688489073967251494> (2026-09-22, review cleared 2026-09-23), and 42-xdp-loadbalancer at <https://juejin.cn/post/7688532185121947658> (2026-09-23), joining Runtime Security, 48-energy, 47-cuda-events, and 46-xdp-test | No known unresolved Juejin publication defect; the machine ledger maps 78/109 sources, with 31 unmatched and 0 open rolling-queue tasks | Monitor [author profile](https://juejin.cn/user/4288563097635144/posts); keep pre-staging the next queue artifact before its slot |
| Medium | Newest confirmed Medium item: ModelOS: what if the operating system managed models instead of processes? at <https://medium.com/@yunwei356/modelos-what-if-the-operating-system-managed-models-instead-of-processes-0d7acaf8babd> (2027-01-01T00:17:05.695Z, LA 2026-12-31 16:17 PST, redeeming the LA 2026-12-01 catch-up slot), feed-QA'd on 2027-01-01 with the visible-page pass carried by that day's radar; since the XDP story described below, Medium also published tutorial 29 Sockops, tutorial 33 Funclatency and this ModelOS post, all recorded in `published.md`. The newest confirmed Medium item was then eBPF Tutorial by Example 21: Programmable Packet Processing with XDP at <https://medium.com/@yunwei356/ebpf-tutorial-by-example-21-programmable-packet-processing-with-xdp-4fcffcea43a9> (2026-12-26T00:17:36.718Z), published by the `publish-posts` workflow through the documented Medium API with topics `ebpf`/`linux`/`tutorial`, self-canonical and QA'd clean on the feed and the visible page; the whole tutorial-gap series (tutorials 11–21, 2026-12-18..12-26) is QA'd in `published.md`. The pre-series API-import defects remain only on the older stories, newest of them Does moving a GPU server's request loop into the kernel save CPU? at <https://medium.com/@yunwei356/does-moving-a-gpu-servers-request-loop-into-the-kernel-save-cpu-d8c070b5bd42> (2026-11-03T14:45:15Z), published by the scheduled `publish-posts` workflow with topics `ebpf`/`gpu`/`kernel` and no `canonical_url`. Its public page carries the same three API-import defects as `medium-5001bb9afab6`: no rendered story title (`h1: 0`, body opens at the Mermaid block), the Mermaid fence kept as raw flowchart code, and the results table flattened into `| ... | — -|` prose rows; both paper links also resolve to <https://medium.com/papers/bpf-gpu-server.pdf> (403) because the source's relative link was sent unchanged. The body itself is complete (~1,976 words, 8 body H3 from the 8 source `##`, full ending, GitHub links intact) | <https://medium.com/@yunwei356/does-moving-a-gpu-servers-request-loop-into-the-kernel-save-cpu-d8c070b5bd42>. `medium-59aff1cc69a5` still renders the pre-restructure 10-H2 Gthulhu body | Repair titles and tables for both API-published stories once a logged-in visible Medium editor session or `MEDIUM_API_KEY` is available; `/p/d8c070b5bd42/edit` and `/p/5001bb9afab6/edit` both still redirect to `/m/signin` |
| DEV Community | Newest confirmed DEV item: ModelOS: what if the operating system managed models instead of processes? at <https://dev.to/yunwei37/modelos-what-if-the-operating-system-managed-models-instead-of-processes-3jii> (2027-01-01T00:14:28Z, LA 2026-12-31 16:14 PST, `publish-posts` run 53060606254), body verified character-exact and visible-page QA carried by that day's radar; DEV also published 49-hid, the bpftrace tutorial and the CUPTI flamegraph after the copy described below, all recorded in `published.md`. eBPF Tutorial by Example 20: tc Traffic Control at <https://dev.to/yunwei37/ebpf-tutorial-by-example-20-tc-traffic-control-224e> (2026-11-25T00:24:40Z) was the newest confirmed DEV item at the time of that check, published from `docs/tutorials/20-tc/README.md` through `publish-posts` run 45516590397 from `draft/media/2026-11-25/20-tc/devto.md`, which is a byte-identical copy of the source (6,238 bytes, same sha256); the public `body_markdown` matches the artifact after the H1 strip character for character (6,185 chars), the visible page renders 1 exact-title h1, 5 body H2, 0 H3, 6 `pre` (`c` x2, `console` x3, `shell` x1) with every fence label intact, 0 leaked fences, 0 images, 0 tables and the complete ending, and the copy carries 0 reactions and 0 comments. Canonical is DEV self rather than eunomia.dev, the twenty-third consecutive API syndication with that defect; the upstream `media-publisher` payload rebuild is still the root cause. The backfill series runs one tutorial per day (LA slots) from `docs/tutorials/`; 79/128 English sources are mapped. |
| Reddit | Historical `u/yunwei123` posts are confirmed for eBPF tutorial, GPTtrace, Code-Survey-like discussion, and Wasm-bpf; see `published.md` | No evidence yet that current 2026 flagship posts were submitted to r/eBPF, r/netsec, r/LocalLLaMA, HN, or lobste.rs | Use Reddit only manually for flagship posts; check subreddit fit before posting |
| Xiaohongshu / RedNote | None confirmed | No account URL or published note URL found; current browser search requires login; public search found no clear `eunomia.dev` / `eunomia-bpf` / `bpftime` / `AgentSight` result | Treat as not started; create account and visual-note workflow only after there is image-card/video capacity |

## Pending Verification

These items need follow-up before moving to `published.md` or clearing them:

| Item | Why it needs verification | Suggested check |
| --- | --- | --- |
| Full Zhihu article history | Profile reports 114 articles; normal visible scrolling collected 113 unique links and exact-title matching resolved two tutorial/blog duplicates | Recheck visible title/keyword matches immediately before publishing any remaining Zhihu-missing tutorial; do not use APIs or hidden endpoints |
| Full X history | `from:yunwei37` search recorded visible project hits, but not a complete account export | Use X advanced search or account data export before declaring the ledger complete |
| Full Reddit history | `author:yunwei123` search recorded visible project hits, but not all comments or deleted/crossposted content | Use Reddit user listing and subreddit search for `eunomia.dev`, `eunomia-bpf`, `bpftime`, `AgentSight` |
| Xiaohongshu login/account | Search results were hidden behind login and no account URL is known | Sign in or provide account URL before doing a definitive platform audit |
| Repo-referenced platform URLs | Some links appear in documentation as references; they may be our posts, partner posts, or citations | Open each URL and confirm author/account before marking as confirmed |

## Add New Pending Items

Use this format when adding a post:

```md
| `source/path.md` | Human title | Not queued / queued | Not published / draft / published URL | Not published / draft / published URL | Next concrete action |
```
