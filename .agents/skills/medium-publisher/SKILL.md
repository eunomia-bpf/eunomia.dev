---
name: medium-publisher
description: Prepare or publish eunomia.dev Markdown articles on Medium through faithful long-form syndication. Use when asked to paste, import, publish, QA, or record Medium posts for blog, tutorial, project, paper, release, or GitHub content. Preserves the English source title and body exactly apart from mechanical rendering fixes, with optional canonical settings, publication authorization, browser QA, follow-up, and media ledger updates.
---

# Medium Publisher

Prepare and publish Medium stories from canonical eunomia.dev content through
the Medium API. Publication authorization follows CLAUDE.md's Precedence Rule
and Publishing section.

## Inputs

- Source Markdown path or source/canonical eunomia.dev URL.
- Source title, optional source subtitle, publication, tags, cover, or optional
  canonical URL.
- Optional GitHub link, paper link, or follow-up plan.

If the source path is missing, inspect `.github/publisher/posts_queue.txt`,
`.github/publisher/media/not-published.md`, and recent `docs/blog/posts/`.

## Platform Entry Points

- Account preflight: `GET https://api.medium.com/v1/me`
- Create post: `POST https://api.medium.com/v1/users/{authorId}/posts`
- New story: <https://medium.com/new-story>
- Import story: <https://medium.com/p/import>
- Stories: <https://medium.com/me/stories/drafts>
- Notifications: <https://medium.com/me/notifications>

Use a browser surface with the logged-in session when UI work is required.

## References

Load `references/platform-preferences.md` when choosing canonical syndication
settings, light Medium metadata/rendering adaptations, title/subtitle/cover,
tags, browser QA, promotion balance, or follow-up. Do not load broad strategy
drafts for routine publishing unless the user asks for campaign or
content-platform planning.

## API-First Platform Boundary

Publish through the documented Medium API by default, using `MEDIUM_API_KEY`
from the local `.env` or an approved secret-backed publisher. Never print,
record, or commit the token. Verify the authenticated account with `/v1/me`,
check the public profile for an exact-title duplicate, and create the story with
`POST /v1/users/{authorId}/posts`.

The Medium API is archived and unsupported, so treat every response as
untrusted until the public story has been checked. Do not use private or hidden
Medium endpoints. Use the visible web editor only for repairs the API cannot
perform, then repeat public-page QA.

If a creation request times out or returns an unknown result, check the public
profile for the exact title before retrying. Make at most one retry; if its
result is also unknown, stop, leave the queue item unfinished, and record the
exception instead of risking duplicate stories.

## Draft Preparation

1. Read the canonical English source and record the source URL, GitHub links,
   and paper links when known.
2. Preserve the source title exactly and keep the body substantively unchanged.
3. Make only mechanical adaptations: remove site front matter or a duplicate
   H1, convert heading levels, repair image URLs/uploads, and preserve readable
   code, tables, formulas, embeds, and links. Set Medium tags, publication,
   cover, and other metadata without changing the article.
4. Preserve GitHub, project, paper, and source links already in the article. Add
   body text or links only after the same source change or an explicit user
   request.
5. If the source is not suitable for Medium, skip it or fix the source first.
   Rewrite, translate, shorten, expand, reorder, or split it only when the user
   explicitly asks for that specific publication.
6. Include the visible article H1 inside the API `content`; the API `title`
   field controls listing and SEO metadata and does not render a story heading.
   Two mechanics decide what survives: `.github/publisher/publish.py` moves the
   artifact's first H1 into `title` and sends the rest as `content`, so duplicate
   the H1 in the upload artifact — the copy the script strips becomes the listing
   title, the copy that stays is the only heading `content` carries. And the story
   title never appears in `content:encoded` on this account's feed, so verify the
   rendered title on the public page itself; a body with no title heading is
   normal and proves nothing either way (`7c5f45691ebd`, 2026-12-13).
   If Medium rejects otherwise valid Markdown with parser error `2012`, convert
   the prepared artifact to semantic HTML and publish with
   `contentFormat: "html"`. Keep no more than three tags because Medium ignores
   additional tags.

## Draft Archive

Before sending the Medium API request, write or update the Medium draft record under
`draft/media/YYYY-MM-DD/<source-slug>/medium.md` using the local date. For
canonical imports, this file may reference the source Markdown body instead of
duplicating it, but it must record the exact source title, optional source
subtitle, canonical
relationship when configured, GitHub/paper links, tags, source/project note if
useful, media choices, and QA state. For long-form posts, finish the
Medium-specific artifact locally before publishing. Use the web editor only for
supported metadata changes or repairs that remain necessary after creation.

## Browser QA


- canonical/import relationship is correct when configured
- the Medium body has not drifted from the canonical article except for
  necessary formatting/link/tag edits
- title matches the source exactly; subtitle is unchanged from the source or
  omitted unless the user requested one
- code blocks, images, embeds, links, and headings render cleanly
- tags are relevant and not spammy
- no confidential or unreleased claims appear
- the API request has not been sent

Before confirmed publishing, inspect the complete local upload artifact. After
confirmed publishing, open the public Medium URL and scroll through the rendered
story from top to bottom before updating the ledger. Verify images actually
load, title/subtitle are not
polluted by site suffixes, headings do not include empty artifacts, tables have
survived or have readable fallbacks, code blocks are not mangled by language
detection labels, canonical settings when configured, source/project links work,
and mobile/narrow rendering is usable when practical. If the public page exposes
a formatting issue, edit the published story through the web UI and repeat the
public-page check.

Two mechanics of the re-hosted asset matter when QA runs from a shell instead of the
browser: `cdn-images-1.medium.com/max/...` answers `301` to the plain URL and `403` to a
fetch that sends no browser user agent, so follow redirects and send one or the image
reads as a false failure; and the account feed takes minutes to carry a new story
(`0f0a7e11dd73` appeared about seven minutes after publication, 2026-12-14), so one
empty poll is not evidence that the publish failed.

Three mechanics of the feed channel decide whether a shell QA pass reads the body correctly. Compare
`<pre>` blocks by stripping markup first and unescaping entities afterwards: Medium serves code text as
`&lt;bpf/bpf_helpers.h&gt;`, so unescaping first turns real code into something the tag-stripping regex
deletes and produces a false mismatch (observed on `800b4b1882f0`, 2026-12-28). And Medium trims blank
lines at both fence edges plus the leading indent of a fence's first line; those are the only expected
differences against the upload artifact, not body loss.
A third: inside `content:encoded` a `<pre>` block's line breaks are `<br>` tags, with no newline characters at all, so
convert `<br>` to newlines before normalising or every multi-line block collapses to one line and reads as a mismatch
(observed on `29e6a9c6155e`, 2026-12-29, where a 32-line C block and two `bash` blocks falsely differed on the first pass).
The strip-then-unescape treatment belongs to the feed side only. The upload artifact is plain Markdown, and
running the same regex over it deletes real text: `#include <bpf/bpf_endian.h>` reads as `#include` and
`<<< ipv4 op = 4, port 18583 -->` disappears, which reported two false block mismatches on `72c96c0c6093`
(2026-12-30). Compare artifact lines verbatim — trim ends and drop a fence's first-line indent, nothing more —
and normalize only the feed's `<pre>`: `<br>` to newlines, strip tags, then unescape.

Three more differences are expected output, not body loss, and each is channel-specific: the feed carries
every source heading, `##` and `###` alike, as `<h4>` while the rendered DOM flattens both levels to `h3`, so
predict heading counts per channel and never read either count as lost text (`e5e5dd4c41b6`, 2026-12-31, where
5 `##` + 3 `###` appeared as 8 `h4` in the feed and 8 `h3` on the page); list markers are supplied by CSS, so a
`- ` bullet's dash and an ordered list's `1.` simply vanish from any text extraction; and Medium sets hair
spaces (U+200A) around em dashes, which reads as two extra tokens per dash against the artifact.

The public story page can be gated while the API and feed answer: the Cloudflare interstitial held every load of
`medium.com/@yunwei356/…` and `/p/<id>` on 2026-12-26, 2026-12-28 and 2026-12-29 (2026-12-27 readable), and a plain fetch
returns 403. The gate is transient, not persistent: it lifted by itself with no sign-in at ~01:39Z on 2026-12-29 (after 17
story loads), at ~01:05Z on 2026-12-30 (after nine) and at 00:28:26Z on 2026-12-31 (after five, ~15 min), in every case
inside the same run, and the visible checks then passed
on the first clear load. So keep re-navigating to the end of the run rather than settling for one retry about forty minutes
after the first block — the visible page is the only place `link[rel=canonical]`, the single-H1 check and image decode can be
closed — and carry them only if it is still holding at the end. Two reading notes: the challenge shell exposes no Ray to the
DOM, so a Ray id can only be quoted from a document the client actually received, and the rendered page fetches story images
from `miro.medium.com`, a rewrite of the `cdn-images-1/max/…` URL that `content:encoded` carries, so a shell check of the
`cdn-images-1` URL is not the request the page makes.

A duplicated leading H1 does not double up in the rendered body. Every `publish.py` Medium copy uploads
Markdown whose first line repeats the `title`, and the visible page QA on 2026-12-27 found exactly one
leading H1 in the article DOM, not two, so Medium drops the body copy of a heading identical to the
title. Keep the duplicate in the artifact — it is what makes the body self-contained — and treat a
doubled title as something to look for on a readable page, never a reason to strip it in advance.

Medium API conversion or import is allowed to preserve the canonical body, but
it is not safe to trust blindly. Specifically check whether titles carried the
source site suffix such as `| eunomia`, whether Markdown tables were flattened into
loose paragraphs, whether image captions are empty placeholders, and whether
code block language labels appeared as prose. If Medium cannot preserve a table
cleanly, replace that table with a readable list or compact prose fallback in
the web editor before publishing.

## Follow-Up

After confirmed publish and public-page QA, capture the Medium URL. Monitor
responses, highlights, private notes, and publication feedback only when the
user asks or follow-up was part of the task. Draft replies that add context
rather than sell.

## Ledger Update

After confirmed publish, update `.github/publisher/media/published.md` with
source path, canonical URL, Medium URL, date, tags/publication, media, and
follow-up notes.

Before final completion, add any Medium-specific issue encountered during this
session to this skill or `references/platform-preferences.md`, then record the
public-page QA result in the draft record. In particular, check that API-created
stories visibly contain their H1 and that HTML conversion preserved images,
headings, code blocks, links, and readable table fallbacks.
