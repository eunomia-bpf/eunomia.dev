# Run log — 2026-12-29 content patrol

- Mode: scheduled/manual `eunomia-content-patrol` run in `/workspaces/repository`
  (`eunomia-bpf/eunomia.dev`, `main`). Window opened at `2026-12-29T00:01Z`
  (LA 2026-12-28 16:01 PST) with an empty `.github/publisher/posts_queue.txt`.
- Child skills: `medium-publisher` (one publication, done by this run in its
  workflow) and `eunomia-social-radar` (one dispatch, window
  `2026-12-28T01:21Z` → `2026-12-29T00:5xZ`, ≈23.7 h). Per-platform monitoring
  detail is in `.github/publisher/media/community-feedback.md`
  (`### 2026-12-29`), not duplicated here.

## Published

- Medium: `docs/tutorials/28-detach/README.md` →
  <https://medium.com/@yunwei356/running-ebpf-after-application-exits-the-lifecycle-of-ebpf-programs-29e6a9c6155e>
  story `29e6a9c6155e`, `publishStatus: public`,
  `publishedAt 1798503163804` = `2026-12-29T00:12:43.804Z` = LA 2026-12-28 16:12 PST
  (spent the LA 12-28 normal slot; the LA 12-01 catch-up slot stays unredeemed).
  API `canonicalUrl` empty, i.e. self-referential; tags `tutorial`/`ebpf`/`linux`.
  Channel: `.github/publisher/posts_queue.txt` → `publish-posts` run `52414749659`
  (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `da702cbac84`);
  the queue was emptied by bot commit `73581ae8ce0`. Not a `排队` row — chosen from
  the ledger gap, under the standing authorization.

## Artifacts

- `draft/media/2026-12-29/28-detach/medium-upload.md` — 134 lines, 9,320 bytes,
  sha256 `c52dbfecf82d7495f5f507ee676eafae0747a93db6c73ee85f34d0ffb198eac6`; equals
  the source plus one duplicated H1 (`diff` vs `docs/tutorials/28-detach/README.md`
  is exactly `2a3,4`).
- `draft/media/2026-12-29/28-detach/medium.md` — publisher record: selection and
  duplicate checks, artifact shape, feed QA result, carried checks, ledger state.
- `local://radar-brief-2026-12-29.md` — the radar's brief.

## Findings

- The previous run's 下一步 note claimed `28-detach` needed no duplicated H1. That
  is wrong against `medium-publisher` ("duplicate the H1 in the upload artifact",
  plus the two mechanics that make it necessary), so the H1 was duplicated. DEV's
  artifact for this source is byte-identical to the source, so nothing else was
  carried from it.
- Feed body QA passed completely (6/6 code blocks line-for-line, 7 headings,
  3 tags, 0 tables, 8/8 URLs, `pubDate` exact). One QA method fact came out of it:
  inside `content:encoded`, a `<pre>` block's line breaks are `<br>` tags with no
  newlines, so `<br>` must be converted before any block comparison. Recorded in
  `.agents/skills/medium-publisher/SKILL.md` and `platforms/medium.json`.
- Source defect, found while checking links: the two `References` URLs at
  `docs/tutorials/28-detach/README.md:129-130` return 404 because they hyphenate
  date path segments that both hosts serve with slashes. Verified live forms
  (both 200): `facebookmicrosites.github.io/bpf/blog/2018-08-31/object-lifetime.html`
  and `bpfman.io/main/blog/2023-09-07/bpfman-a-novel-way-to-manage-ebpf`. The
  hyphenated URLs are also live on `https://eunomia.dev/tutorials/28-detach/`, so
  both platform copies inherit them and the repair belongs upstream in
  `bpf-developer-tutorial` (not cloned here). Verify such pairs with `/` escaped in
  the output — terminal display collapses `/2018/08/31/` into `-2018-08-31-`.
- Browser state: CDP 9222 healthy on the first probe (`Chrome/146.0.7680.31`,
  supervisor pid 43457 since 2026-12-25 08:01:41), fifth consecutive run with no
  `runuser`/ownership repair; `omp.browser.headless` still fails `exit=21`.

## Blockers

- Medium's public HTML surface (story page, `/p/<id>`, signed-out profile,
  signed-out `search/posts?q=`) stayed behind the Cloudflare interstitial for the
  whole window — 17 story loads plus one each of the other three — while the
  official feed answered 200 from the same host, so it is a per-path/per-session
  challenge, not an outage. Carried, with the exact missing condition (the gate
  lifting, or the operator signing in): rendered title plus
  `link[rel=canonical]`/`og:url` for `29e6a9c6155e` and `800b4b1882f0`, and the
  clap/response baseline for `45aafc85f19f`, `4fcffcea43a9`, `ff9bdd9268f3`,
  `800b4b1882f0`, `29e6a9c6155e`.
- The LA 12-01 catch-up slot stays unredeemed: Medium cannot publish twice on the
  same LA day, and no other platform is executable — all account surfaces are
  signed out and only `MEDIUM_API_KEY`/`DEV_TO_API_KEY` could carry a publish, and
  neither key is present locally, so the secret-backed `publish-posts` workflow
  remains the only channel.

## Ledger

- `platforms/medium.json`: +1 `published` row, +1 `confirmed_source_urls` mapping
  (→ 82 of 128 target sources mapped), +1 `browser_observations`,
  `pending_verification` item 3 extended, `last_checked` → 2026-12-29.
- `published.md` (LF): new confirmed row for this story; coverage sentence
  81/128 → 82/128; `Last checked:` → 2026-12-29.
- `not-published.md` (CRLF): new 2026-12-29 paragraph; the 2026-11-28 paragraph's
  "Medium still has no copy of this source" clause corrected; `Last checked:` →
  2026-12-29.
- `sources.json` and `media/README.md` summary dates → 2026-12-29; radar files
  (`community-feedback.md`, non-Medium `platforms/*.json`) written by the radar and
  committed separately.
- `python .github/publisher/media/check_media_ledger.py --show-missing` exits 0;
  Medium 82/128, 16 unmapped English tutorial paths, 11 of them publish candidates.

## Next concrete action

On the next LA slot (LA 2026-12-29, from `2026-12-29T08:00Z`): publish
`docs/tutorials/29-sockops/README.md` to Medium. Its DEV artifact
`draft/media/2026-11-29/29-sockops/devto.md` differs from the current source in
exactly one line — `:21` rewrites the relative image `![merbridge](merbridge.png)`
to `https://eunomia.dev/_content-assets/docs/tutorials/29-sockops/merbridge.png`
(verified 200), a mechanically-needed rewrite that also fixes a source defect for
Medium — so the upload is that artifact plus a duplicated H1. Keep the image URL
absolute.
