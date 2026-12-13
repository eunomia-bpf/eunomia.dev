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
- [ ] Official creation recorded by the `publish-posts` run log (`publishStatus` / Medium URL).
- [ ] Public-page QA of the live story: visible H1, complete body, 7 body H2, the `lean`
      code block, the figure loaded, the two rewritten links resolving, three tags.
- [ ] Medium ledger, `published.md`, `not-published.md`, and the rolling queue updated.
