# DEV Community Platform Preferences

## Source Notes

- DEV uses a Markdown editor with Jekyll front matter, supports Liquid embeds,
  and shareable unpublished draft links.
- DEV formatting guidance says the post title is the H1, so body headings should
  start at H2. It also emphasizes image descriptions, limited emoji use, and
  checking Markdown before publishing.

## Style And Positioning

- DEV should feel like a practical developer post: concrete setup, code,
  commands, result, and what to try next.
- For eunomia.dev long-form posts, default to English canonical syndication.
  Preserve the source title exactly and keep the body substantively unchanged.
  Only fix frontmatter/rendering and set platform metadata. Rewrite only when
  the user explicitly requests it for that publication.
- Keep the 80% contribution / 20% promotion ratio. The article should stand on
  DEV even though it links back to eunomia.dev or GitHub.
- Treat the project as a reproducible implementation, not a banner ad.

## Audience

- Developers looking for tutorials, examples, debugging notes, and practical
  comparisons.
- For eunomia.dev topics: backend, Linux, cloud-native, AI-agent, security,
  observability, and OSS readers.

## Syndication Rules

- Convert site frontmatter to DEV fields and add `canonical_url` for syndicated
  posts when known and convenient. Do not add a visible body source link solely
  to satisfy a checklist.
- Do not turn a research article into a fake tutorial. Keep the canonical body
  when it already has a developer-relevant problem, artifact, mechanism, or
  implementation lesson.
- Preserve the opening and section order. If either needs a content fix, update
  the source first or skip syndication.
- Keep code examples copy-pasteable with expected output when possible.
- Use up to a small set of focused tags; do not tag every adjacent topic.
- Do not split a syndicated source into a series because of length. Series and
  restructuring require an explicit user request.

## Adaptation Workflow

- Extract the source facts before drafting: developer task, prerequisites,
  commands/code, expected result, GitHub path, source URL, and failure mode.
- Decide whether the post is canonical syndication, tutorial, debugging note,
  comparison, series part, or practical announcement. Do not publish thin
  updates without developer value.
- Keep the first screen useful: what the reader can build, inspect, reproduce,
  or avoid.
- Use specific GitHub, docs, paper, or project links when they support the task.
  A visible eunomia.dev original/canonical note is optional.
- For long-form posts, finish the DEV frontmatter and Markdown artifact locally
  before opening the editor. Use the web editor for preview, metadata, and
  publish flow instead of structural repair.
- Run the anti-AI pass: remove "ultimate guide" without scope, "deep dive",
  "unlock", "game changer", abstract benefit stacks, and examples that do not
  run.

## Short-Form Style

- DEV short-form surfaces are titles, descriptions, series blurbs, comments, and
  short practical posts.
- Start with what the developer can reproduce, inspect, or debug.
- Include one concrete artifact: command, code snippet, GitHub example path,
  error message, benchmark result, or environment version.
- Avoid AI-tell phrasing: "ultimate guide" without scope, generic "deep dive",
  "unlock", "game changer", abstract benefit stacks, and examples that do not
  run.
- For comments, answer with code/version context or a link to the exact repo
  issue/docs section. Do not reply with generic appreciation only.
- If a short post lacks runnable detail, save it as a draft idea until there is
  a reproducible example.
- Titles for original short DEV posts should name the task and boundary. This
  does not authorize changing a syndicated long-form title.
- Descriptions should contain one problem, one mechanism/result, and one reason
  the author knows this from implementation work.

## Browser Checks

- Preview Markdown rendering before publishing.
- Use the DEV web editor and visible submit buttons; do not publish through DEV
  APIs or background endpoints.
- Check H2/H3 hierarchy, code highlighting, image rendering, and embeds.
- Check `canonical_url` when configured and draft visibility.
- Check that GitHub links point to specific repos, examples, issues, or docs.
- After publishing, open the public DEV URL and scroll the rendered post from
  top to bottom before marking the post complete.
- Fix public-page issues through the DEV web UI and re-check. Common issues
  include duplicated canonical/source notes, wrong tags, broken images, heading
  artifacts, and code fences rendered as plain prose.
- Verify selected tag chips after every tag change. Typed-but-unaccepted tags
  are not selected tags.
- With `canonical_url` enabled, rely on DEV's built-in "Originally published"
  notice unless a manual source note adds distinct value.
- Verify exact image URLs before saving. Guessed eunomia.dev article-relative
  image URLs may 404; use actual rendered URLs, stable GitHub raw URLs for
  public repository images, or DEV web-editor uploads, then full-scroll the
  public page so lazy-loaded images enter the viewport.
- External SVG sources break on the rendered page. DEV rewrites every body
  image through `media2.dev.to/dynamic/image/...format=auto/<encoded url>`;
  for an external `.svg` that proxy answers `200 image/webp` while returning
  the raw SVG bytes, and Chromium refuses the mismatch, leaving an empty box
  (`naturalWidth: 0`). `format=png` on the same proxy returns a decodable image
  (re-measured 2026-12-11 in the visible browser: 1200x242/262/302 against the
  source SVGs), but the artifact cannot set that flag on DEV's own wrapper.
  Two workarounds: rasterize the figure to PNG and publish the PNG URL, or
  publish a URL already pre-wrapped as `...format=png/<encoded svg>` — DEV's
  outer `format=auto` wrap then still decodes (measured 800x400 for a
  1200x262 source), so the figure survives, but that outer wrap resizes to
  DEV's own canvas and can crop: after publishing, open the public page and
  check each image's rendered box, not just `naturalWidth` or `complete`.
  Editor upload remains the option with no size risk.
- A freshly published URL can answer `404: Page Not Found` for over an hour
  while the article is already live: the per-article API, the author RSS feed,
  `/api/articles?tag=…`, and the profile HTML still list it, and other Fastly
  edges serve `200`. Measured 2026-11-11: 00:24Z to 01:44Z, `age` climbing
  from 71 s to 4,612 s with one identical `x-request-id` on every hit, and
  neither a cache-busting query string nor `Cache-Control: no-cache` evicted
  it. `/api/articles/<user>/<slug>` shares the same 404 and recovers with the
  page, so it does **not** prove the post is unlisted — only the record-level
  `/api/articles/<id>` lookup distinguishes caching from a real state change.
  Trust the id lookup, then re-run the full DOM QA once the URL resolves;
  never re-publish, which would create a duplicate.

## Post-Publish Follow-Up

- Watch comments for reproducibility failures, version drift, or missing
  context.
- Reply with commands, links, and corrections.
- Turn recurring questions into docs/tutorial updates and record them in the
  publishing ledger.
