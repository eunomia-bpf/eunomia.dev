# Run log — 2026-12-31 content patrol

- Mode: manual `eunomia-content-patrol` run in `/workspaces/repository`
  (`eunomia-bpf/eunomia.dev`, `main`). Window opened at `2026-12-31T00:00Z`
  (LA 2026-12-30 16:00 PST) with an empty `.github/publisher/posts_queue.txt`.
- Child skills: one `eunomia-social-radar` (background, 33 min 45 s, visible-browser
  monitoring; it wrote `.github/publisher/media/community-feedback.md`
  (`### 2026-12-31`), the `browser_observations` + `last_checked` rows for
  `devto`/`hackernews`/`x`/`linkedin`/`zhihu`/`juejin`/`reddit`/`lobsters`, and two
  radar-skill mechanics). Per-platform monitoring detail lives there, not here. The
  Medium publication was executed in this lane under `medium-publisher` (API-first,
  no browser), so no separate publisher child was dispatched;
  `draft/media/2026-12-31/33-funclatency/medium.md` is that record.
- Brief given to the radar: `local://radar-brief-20261231.md`.

## Published

- Medium: `docs/tutorials/33-funclatency/README.md` →
  <https://medium.com/@yunwei356/measuring-function-latency-with-ebpf-e5e5dd4c41b6>
  story `e5e5dd4c41b6`, `publishStatus: public`,
  `publishedAt 1798675614591` = `2026-12-31T00:06:54.591Z` = LA 2026-12-30 16:06 PST
  (spent the LA 12-30 normal slot; the LA 12-01 catch-up slot stays unredeemed).
  API `canonicalUrl` empty, i.e. self-referential; tags requested `ebpf`/`linux`/
  `tutorial`, returned by the API as `linux`/`tutorial`/`ebpf`.
- Channel: `.github/publisher/posts_queue.txt` → `publish-posts` run `52867569171`
  (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `85d588aad3a`);
  the queue was emptied by bot commit `21cc93dca4b`. Selected from the ledger gap —
  Medium 83/128 at window open, this source the first publishable English tutorial
  gap — under the standing authorization; there was no `排队` row to take.

## Artifacts

- `draft/media/2026-12-31/33-funclatency/medium-upload.md` — 193 lines, 10,346 bytes,
  sha256 `735dd05f31a88d95617c14435d8644817e2e6431aed20ee55a81fc2e47983342`; equals the
  source plus one duplicated H1 (`diff` is exactly `2a3,4`). Source unchanged since
  `34eb7423d73`: 191 lines, 10,306 bytes, sha256
  `03ec8031d72594ff88f9978981929915eabd4023499514f4296945ea6e736eb3`.
- `draft/media/2026-12-31/33-funclatency/medium.md` — publisher record, now in the
  published / QA-passed state.

## Findings

- **The upload came from the source, not from a DEV copy, and that was the right
  call.** No DEV artifact for this source exists in the repository —
  `draft/media/2026-09-29/33-funclatency/` holds only the Juejin Chinese `juejin.md` /
  `juejin-body.md` — and DEV's public `body_markdown` (article `2020904`, slug `2ogk`,
  `published_code` `2024-09-30T17:47:47Z`) is a subset of the source: it drops the
  `> The complete source code: …/tree/main/src/33-funclatency` blockquote the source
  carries at `:7`. A DEV-side omission is not a repair, so carrying the DEV text would
  have removed a line the canonical page has.
- **That read corrected two records.** The DEV copy of this source is `2ogk` /
  `2020904` / `2024-09-30`, not article `5141742` on 2026-12-05 as the 2026-12-30 queue
  note said (`5141742` is `3o09`, 29-sockops), and it is a `devto.json` mapping only —
  "DEV copy already in the repository" was wrong and is corrected in `not-published.md`.
  The queue's own 2026-12-30 section already named `2ogk` and 2024-09-29, so the two
  surfaces now agree.
- **One open defect is the source's, not the platform's.** `README.md:185-187` splits a
  sentence into `This` / blank line / ` blog post covered …`. Medium renders
  `<p>This</p><p>blog post covered …</p>` and <https://eunomia.dev/tutorials/33-funclatency/>
  renders the same split, so the repair belongs in `docs/**`, which the patrol does not
  edit. Feed-level checks are unaffected.
- **The Medium denominator moved from 128 to 129.** `docs/blog/posts/ebpfos.md` (plus
  `ebpfos.zh.md`) landed on `main` on 2026-12-30, so the English source set is 58 and the
  Chinese set 42. Medium coverage is therefore 84/129, Zhihu/Juejin read 113, and the new
  English blog post is an unmapped, unqueued gap rather than a tutorial gap.
- Three Medium QA mechanics were reusable rather than one-off, and are recorded in
  `.agents/skills/medium-publisher/SKILL.md`: the feed carries every source heading as
  `<h4>` while the rendered DOM flattens `##` and `###` to `h3`; `<ul>`/`<ol>` markers are
  CSS-supplied, so `-` and `1.` vanish from any text extraction; and Medium sets U+200A
  hair spaces around em dashes. Each produced token-level "differences" that are not body
  loss.
- Browser state: CDP 9222 was down and the relaunch hit the missing
  `/usr/local/bin/runuser` for the eleventh time; repaired with
  `sudo -n ln -sfn /usr/sbin/runuser /usr/local/bin/runuser`, after which the supervisor
  logged `Chromium ready on 127.0.0.1:9222, pid=14571` (`Chrome/146.0.7680.31`). The
  working call remains `browser.open({ name, url, app: { cdp_url: "http://127.0.0.1:9222" } })`;
  `omp.browser.headless` still fails `exit=21`, and CDP exposes one page target, so tab
  names isolate nothing.
- Monitoring (detail in `community-feedback.md`): no engagement action was due and none was
  taken. The radar's Lobsters re-check returned to 2/2 hits, which closes yesterday's
  "term search stopped matching" item as a provider artifact and confirms the new method —
  read a zero only with a control query. X 2,075 / 1,112 views (+3 / +6, interactions
  flat); Juejin 33-funclatency copy first read 38 阅读; Zhihu `p/844517627` first read
  赞同 2 / 收藏 5; DEV flat at 95 posts, `2ogk` at 2 reactions; HN 14 hits with 0 real for
  the eleventh clean day. LinkedIn carries one unanswered question (Zhicheng Zhao on the
  AI agent observability post) that needs operator authorization, so no reply was sent.
  issue #239 now reads "fix in #240", but PR #240 is still open — the three weekly reports
  and `.omp/config.yml` are still absent from `main` and `mkdocs.yaml` still carries
  `mailto:yusheng@eunomia.dev` four times.

## Blockers

- Medium's public HTML surface was gated, then not (resolved inside the window): the
  Cloudflare shell held at 00:13Z, 00:14:37Z, 00:14:52Z, 00:17:44Z and 00:20:53Z and
  cleared by itself at 00:28:26Z — the fastest December pass (~15 min, five loads). The
  radar closed every carried check on the first clear load: exact rendered title, exactly
  one `h1`, `link[rel=canonical]` = `og:url` = the story's own URL (seventh consecutive
  December story read self-canonical), the source's 5 `##` + 3 `###` as eight headings in
  order, 3 `pre`, 0 tables, 0 content images (the source has none), 0 claps / 0 responses,
  and a signed-out exact-title search returning this story alone. Nothing is carried from
  this run on Medium.
- Feed body QA passed completely (`lastBuildDate Thu, 31 Dec 2026 00:10:00 GMT`, ~3 min
  after publication; a second poll at 00:27:29Z agreed): newest item, `pubDate`
  second-for-second with the API, 3 categories, 3 `pre` equal to the 3 artifact fences
  line-for-line (112 lines), 8 `h4` = the artifact's 5 `##` + 3 `###`, 0 H1 in
  `content:encoded`, 0 tables, 0 leftover fences, the only `img` the
  `medium.com/_/stat` pixel, and the 6 content links identical to the artifact's 6 unique
  URLs, all returning 200 on 2026-12-31.
- Local credentials unchanged: `MEDIUM_API_KEY` / `DEV_TO_API_KEY` are absent, so the
  secret-backed `publish-posts` workflow is the only Medium channel. The LA 12-01 catch-up
  slot stays unredeemed — Medium cannot publish twice on one LA day, and no other platform
  is executable (Zhihu without `z_c0`, Juejin on its generic login, DEV
  `/magic_links/new`, LinkedIn without `li_at`, X without `auth_token`; DEV and Juejin have
  no candidate left in the queue).

## Ledger

- `platforms/medium.json`: +1 `published` row (→ 25 rows), +1 `confirmed_source_urls`
  mapping (→ 84 of 129 target sources mapped), +1 `browser_observations`,
  `last_checked` → 2026-12-31; rewritten with `json.dumps(indent=2, ensure_ascii=False)`,
  which round-trips the file byte-for-byte.
- `published.md` (LF): new confirmed row as the first data row of the Medium table;
  coverage sentence → 84 of 129 with the `ebpfos.md` denominator note; `Last checked:` →
  2026-12-31.
- `not-published.md` (CRLF preserved): new 2026-12-31 paragraph; the 2026-12-30
  paragraph's DEV claims corrected in place; `Last checked:` → 2026-12-31.
- `sources.json` and `media/README.md` summary dates → 2026-12-31; radar files
  (`community-feedback.md`, the eight non-Medium `platforms/*.json`) and the radar skill
  were written by the radar child.
- `python3 .github/publisher/media/check_media_ledger.py` exits 0: Medium 84/129,
  45 not published, 106 confirmed entries, 0 confirmed without `source_path`; 14 unmapped
  English tutorial paths remain, 9 of them publish candidates (`35-user-ringbuf` next).

## Next concrete action

Publish `docs/tutorials/35-user-ringbuf/README.md` to Medium on the next LA slot (LA
2026-12-31, which the daily cadence reaches at about `2027-01-01T00:0xZ`; `18-further-reading`
sits ahead of it in the checker list but is a directory page, not an article). Check first
whether any DEV artifact for it exists in the repository and whether DEV's public
`body_markdown` carries fixes the source lacks — if it only omits lines, build
`draft/media/2027-01-01/35-user-ringbuf/medium-upload.md` from the English source plus one
duplicated H1, as today. Then run the feed QA with both mechanics (feed `<br>`→newline,
strip-then-unescape on the feed side only, and expect `h4`/no-list-marker/hair-space
differences), and keep re-navigating the story page until the gate clears, because the
visible-page checks are the only way to close canonical, single-H1 and image-decode. Two
re-reads fall due: the ~48 h clap check for `72c96c0c6093` (29-sockops) at about
`2027-01-01T00:1xZ`, and the first-ever reading of the Medium copy of this source.
