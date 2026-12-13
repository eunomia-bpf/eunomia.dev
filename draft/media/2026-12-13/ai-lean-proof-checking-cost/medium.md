# Medium publication artifact

Platform: Medium

Source body: `docs/blog/posts/ai-lean-proof-checking-cost.md` (`date: 2026-11-06`,
69 lines / 8,468 bytes)

Source page: <https://eunomia.dev/blog/2026/11/06/ai-lean-proof-checking-cost/>

Title: AI Now Writes Lean Proofs Faster Than Lean Can Check Them (source H1, verbatim)

Subtitle: omitted

Canonical URL: not configured — the `publish-posts` publisher sends no
`canonical_url`, so Medium self-canonicalizes (same state as every other
API-created story on this account, `d8c070b5bd42` and `5001bb9afab6` included).

Related copy already published: DEV <https://dev.to/yunwei37/ai-now-writes-lean-proofs-faster-than-lean-can-check-them-51mh>
(`devto-51mh`, 2026-11-08) from `draft/media/2026-11-08/ai-lean-proof-checking-cost/devto.md`.
X post <https://x.com/yunwei37/status/2122736534206181608>; LinkedIn activity
`7528503602819149824`. This run adds the missing Medium copy only.

Paper: <https://eunomia.dev/_content-assets/docs/papers/proofserve.pdf>

GitHub: <https://github.com/yunwei37/proofserve> (release tag `v0.1.0` linked in the body)

Topics: `ai`, `formal-verification`, `programming` (three; Medium ignores a fourth,
so the DEV set `ai`/`performance`/`programming`/`opensource` is narrowed here)

Upload body: `medium-upload.md`

Mechanical adaptations, and nothing else:

- Duplicated the source H1 (lines 7–8). `publish.py` strips the first H1 into the API
  `title` field and sends the rest as `content`; Medium does not render its `title` field
  in the story body, so the second copy is what makes the visible article H1 appear
  (`medium-publisher` Draft Preparation rule 6). The body therefore starts with one H1.
- Figure 1 (source line 21) rewritten to the absolute
  `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/ai-lean-checking-fig1.png`
  (probed 200, `image/png`, 340,748 bytes).
- The technical-report link (source line 69) rewritten from `../../papers/proofserve.pdf`
  to `https://eunomia.dev/_content-assets/docs/papers/proofserve.pdf` (probed 200,
  `application/pdf`, 285,894 bytes). The un-prefixed `/papers/proofserve.pdf` is 404;
  sending the relative link unchanged is what left `d8c070b5bd42` with a dead paper link.
- Everything else verbatim, including the YAML front matter (stripped by `publish.py`)
  and the `<!-- more -->` excerpt marker (dropped by Medium's Markdown import; both
  2026-11-01/11-03 Medium stories show no comment markers in their public HTML).
- No tables and no Mermaid in this source: one ` ```lean ` fence (source lines 33–35) and
  one image, so the two rendering defects that damaged the two earlier API stories do not
  apply here.

Queue entry: `{"path": "draft/media/2026-12-13/ai-lean-proof-checking-cost/medium-upload.md", "tags": ["ai", "formal-verification", "programming"]}`
in `.github/publisher/posts_queue.txt`, published with
`gh workflow run publish-posts.yml -f platforms=medium -f publish_count=1 -f draft_only=false`.

## Checks

- [x] No Medium ledger entry for this `source_path`, and no Medium copy of this exact title
      in `published.md` (its only row is `devto-51mh`); `not-published.md` states the Medium
      copy is still unpublished; `check_media_ledger.py --show-missing --platform medium`
      lists `docs/blog/posts/ai-lean-proof-checking-cost.md` as missing.
- [x] Public web search for the exact title returns eunomia.dev, DEV, LinkedIn and X — no
      medium.com story with this title.
- [x] `medium-upload.md` differs from the source by exactly the two URL rewrites and the
      duplicated H1; both rewritten targets probed 200 before publishing.
- [x] `publish.py` preview shows the exact title and a body that begins with the visible H1.
- [x] Official creation recorded by the `publish-posts` run log (run 49050271783, exit 0):
      `platform: medium`, `success: true`, `id: 7c5f45691ebd`,
      `url: https://medium.com/@yunwei356/ai-now-writes-lean-proofs-faster-than-lean-can-check-them-7c5f45691ebd`,
      `publishStatus: public`, `publishedAt: 2026-12-13T01:19:55Z` (LA 2026-12-12 17:19:55 PST),
      `canonicalUrl: ""`, tags `programming`/`ai`/`formal-verification`; queue cleared by the workflow.
- [x] Body QA, through the official `medium.com/feed/@yunwei356` item rather than the page DOM:
      every medium.com document load in the visible Chrome profile stayed on the Cloudflare
      `Just a moment...` interstitial across six attempts (Rays `a6912ebf9e77e34e` …
      `a69157f1fc25e34e`, including `medium.com/` held 35 s with no Turnstile widget to click),
      while the feed served 200 with no challenge. It carries the exact title, the three tags,
      1,419 body words against this artifact's 1,441 (token ratio 0.9860; the only differences are
      the two stripped H1 copies and typographic apostrophes), 7 body headings matching the 7
      source `##`, the one `lean` code block intact, 0 tables, no `<!-- more -->` marker, the figure
      rehosted live on `cdn-images-1.medium.com` (1024x644, alt text intact) and the 5 external links
      resolving to Cerebras, SemiAnalysis, the ProofServe repository, its `v0.1.0` tag, and the
      absolute PDF. Outstanding: DOM-level confirmation of the rendered H1 size and the on-page
      heading hierarchy, which needs the interstitial to clear or a signed-in session.
- [x] Medium ledger (`medium-7c5f45691ebd` + `confirmed_source_urls` + `last_checked`),
      `published.md`, `not-published.md`, `sources.json`, and the rolling queue updated;
      `check_media_ledger.py` exits 0 with Medium 69/128.
