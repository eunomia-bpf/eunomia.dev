# Media Publishing Notes

Last checked: 2027-01-02

This folder records cross-platform publishing state, public-page QA, and
community feedback for eunomia.dev content.

Canonical machine-readable ledgers use one JSON file per platform under [platforms/](platforms/), with shared source scanning rules in [sources.json](sources.json). To refresh the per-platform coverage count, run:

```bash
python .github/publisher/media/check_media_ledger.py --show-missing
```

The same command also fails when the readable snapshot [published.md](published.md) has
drifted from the ledgers: every confirmed entry's `url` (or `evidence_url`, when no
permalink was captured) must appear in the snapshot. Keep the snapshot and the
ledgers current in the same change so the human-readable view never under-reports
what was published. Point at a different snapshot with `--snapshot`.

It also fails when a summary date lags the ledgers: the `last_checked` value in
[sources.json](sources.json) and the `Last checked:` line in the snapshot must
each be at least as recent as the newest `last_checked` among
[platforms/](platforms/). Those two files are cross-platform summaries, so a
stale date there misstates how recently the ledger was verified even when every
row is correct.

## Current Setup

Medium and DEV.to are API-first. Use their documented endpoints with local
`MEDIUM_API_KEY` and `DEV_TO_API_KEY` credentials, or the approved secret-backed
publisher in `.github/publisher/`. Never print or commit credentials. Check for
an exact-title duplicate before creation, then inspect the complete public page
in a normal visible browser after publication.

Deploy-trigger gotcha: `Deploy Static App` builds from `main` and skips itself
as stale when `main` has moved past the pushed SHA. Two commits here can cause
that. The publish workflow's own `Published post and updated queue [skip ci]`
commit lands seconds after ours, and GitHub matches `[skip ci]` anywhere in a
commit message, so writing it in *our* message also suppresses the whole push
event. Either way the source fix reaches git but not `app/out`; re-run with
`gh workflow run app-static-pages.yml --ref main` and confirm the changed
markup in the deployed HTML before calling a content fix done.

Dispatch gotcha: `gh workflow run` can print `Error: failed to parse: value expected`
yet the run has in fact been created (2026-12-28: run 52193059855 published the
queued post, and the retry's run 52193128754 read `No posts in queue to publish` and
published nothing). Confirm with `gh run list` before re-dispatching, so a loud
failure never becomes a duplicate story.

Stale-tree gotcha: an agent can commit from an old checkout and delete files it never
opened. On 2026-12-30 the patrol found that `9c60ae1aba2` ("docs(ebpf-qa) … precedent
wording") had removed 8,716 lines its message does not mention — every file in this
folder, `draft/plan/publishing-queue.zh.md`, all December `draft/media/**` records, three
skill files, the public contact email, and three weekly report pages — which made
`publish-posts` fail with `Error: Post file not found` on an artifact that existed in the
previous commit. Two checks catch it: `git log --name-status <last-good>..HEAD -- <your
paths>` before publishing, and `check_media_ledger.py`, which exits 2 when a summary date
lags the ledgers. Restore forward from the last good tree; do not revert. Tracked in
issue #239.

Browser concurrency limit: CDP 9222 exposes exactly one page target — `/json/list`
returns one page however many tabs are opened — so tab names do not isolate agents,
and every `open`/`goto` navigates that same shared visible tab. A patrol and the
radar running at once interrupt each other's pages, which is enough to keep a
Cloudflare pass-through from ever completing. Serialize browser ownership between
lanes (or run a second profile on another port); do not rely on tab naming.

The legacy shared `publish.py` path removes the source H1 before sending a
shared content body. Medium's API does not render its separate `title` field in
the article body, so any shared publisher must explicitly restore the visible
H1 for Medium. Medium may also reject Markdown with parser error `2012`; the
reliable fallback is semantic HTML generated from the prepared local artifact.

Zhihu and Juejin currently need browser-based manual review because their editors, account state, category/tag choices, and final publish dialogs are platform UI workflows rather than stable local APIs.

Other social/media platforms remain visible-browser-only. Never use hidden
endpoints or background interfaces. API response data establishes creation for
Medium and DEV.to, while normal browser interaction establishes final rendered
QA and ongoing community observations.

## Recommended Model

1. Keep the canonical draft in `docs/blog/posts/` or the relevant docs/tutorial source. Default coverage intentionally excludes legacy `docs/blogs/` pages.
2. Use `.github/publisher/posts_queue.txt` only as an optional Medium/DEV.to
   input queue; use `platforms/*.json` as the canonical cross-platform ledger,
   with `published.md` and `not-published.md` as readable snapshots.
3. Prepare a platform copy before calling the API or opening an editor:
   - Remove YAML front matter.
   - Keep one clear H1 title.
   - Convert relative image links to public `https://eunomia.dev/...` URLs or upload images through the platform editor.
   - Review code blocks, tables, Mermaid, math, footnotes, and HTML blocks after paste/import.
4. Publication authorization follows CLAUDE.md's Publishing section (a
   `排队` item run through `eunomia-content-patrol` counts as authorized;
   comments, likes, follows, reposts, and other social actions do not).
5. After a real publish, add the platform URL to `published.md` and remove/update the item in `not-published.md`.

## What Others Do

The safest common pattern is "Markdown source, platform editor confirmation." OpenWrite describes a Chrome-extension workflow where Markdown is written once, distributed to multiple platforms, then confirmed in each platform editor before publishing: <https://openwrite.cn/>.

For Juejin, the old xitu/gold-miner guide still captures the core flow: enter the write page, fill title, paste Markdown, choose category and tags, optionally upload a cover, then publish. It also emphasizes selecting accurate categories and tags: <https://github.com/xitu/gold-miner/wiki/%E5%88%86%E4%BA%AB%E5%88%B0%E6%8E%98%E9%87%91%E6%8C%87%E5%8D%97>.

For Zhihu, Markdown import/paste needs extra QA. Community tooling such as `md2zhihu` exists because Zhihu formatting can need conversion for tables, formulas, and images: <https://blog.openacid.com/toolkit/md2zhihu/>.

## Local Skills And Ledgers

- Canonical Zhihu skill: [`../../../.agents/skills/zhihu-publisher/SKILL.md`](../../../.agents/skills/zhihu-publisher/SKILL.md)
- Canonical Juejin skill: [`../../../.agents/skills/juejin-publisher/SKILL.md`](../../../.agents/skills/juejin-publisher/SKILL.md)
- Canonical Xiaohongshu skill: [`../../../.agents/skills/xiaohongshu-publisher/SKILL.md`](../../../.agents/skills/xiaohongshu-publisher/SKILL.md)
- Daily content patrol skill: [`../../../.agents/skills/eunomia-content-patrol/SKILL.md`](../../../.agents/skills/eunomia-content-patrol/SKILL.md)
- Media Zhihu notes: [zhihu-skill.md](zhihu-skill.md)
- Media Juejin notes: [juejin-skill.md](juejin-skill.md)
- Source-set config: [sources.json](sources.json)
- Per-platform JSON ledgers: [platforms/](platforms/)
- [Community feedback ledger](community-feedback.md)
- Ledger checker: [check_media_ledger.py](check_media_ledger.py)
- [Confirmed published items](published.md)
- [Not published / pending items](not-published.md)

## Editor Screenshots

These screenshots were captured from the logged-in browser session without publishing anything. Future platform checks should default to the sidebar / in-app browser.

![Zhihu publish page](screenshots/zhihu-publish-page.png)

![Juejin publish page](screenshots/juejin-publish-page.png)
