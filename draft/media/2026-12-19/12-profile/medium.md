# Medium draft record — eBPF Tutorial by Example 12 (profile)

- Source: `docs/tutorials/12-profile/README.md` (429 lines, 18,575 bytes, sha256 `227592390c9caebf699eba0d0bf8e1937621bafc3197aef6885cec8608de69a8`)
- Canonical page: <https://eunomia.dev/tutorials/12-profile/> (HTTP 200, self-canonical, 1 h1 / 2 h2 / 3 h3 / 15 `pre`); `/zh/tutorials/12-profile/` also 200.
- Upload artifact: `draft/media/2026-12-19/12-profile/medium-upload.md` (431 lines, 18,659 bytes)
- Title (exact source H1): `eBPF Tutorial by Example 12: Using eBPF Program Profile for Performance Analysis`
- Subtitle: none (source has none)
- Tags: `ebpf`, `linux`, `tutorial` (Medium keeps at most three; matches the account's tutorial precedent `medium-24b869824e96` and the DEV copy `devto-4im2`)
- Canonical relationship: not set — Medium is not configured for a canonical URL on this account; every ledger row carries `canonical_url: null`, and `publish.py` never sends the field.
- Images: none in source; cover: none. Tables: none. Mermaid: none.
- External links kept from the source: `https://rustwiki.org/en/cargo/getting-started/installation.html` (the only link in the article; already absolute). No relative links, no relative images.
- Source/project note: second item of the Medium tutorial gap found by the 2026-12-18 patrol (23 tutorial READMEs have no Medium ledger row; 22 of them are already syndicated on DEV, which is what makes it a publication gap rather than an unsuitable-source decision). Sequence order decides the pick: `11-bootstrap` was published 2026-12-18, so `12-profile` is next.

## Mechanical adaptations (the whole delta from the source)

One change only: the H1 is duplicated (lines 1 and 3). `.github/publisher/publish.py::remove_title_from_content` moves the artifact's first H1 into the API `title` and sends the rest as `content`; the duplicate is the heading `content` carries, which is what fixes the "story with no visible title" defect class (`5001bb9afab6`, `d8c070b5bd42`).

Unlike `4-opensnoop`, `8-exitsnoop` and `11-bootstrap`, this English source needs no content repair: `12-profile` has no fused `if` line, no inline ` ``` ` glued to a code line, and no stray `".` in a sample-output header. Its DEV copy (`draft/media/2026-11-19/12-profile/devto.md`, article `4im2`) was a byte-identical source copy for the same reason.

No rewriting, shortening, reordering, or translation.

## Duplicate checks (pre-publish, all three channels clean)

- `medium.json`: `12-profile` absent from `published` (12 rows) and from `confirmed_source_urls`.
- `published.md`: the exact title appears once, at line 339, and that row is the DEV copy `devto-4im2` (2026-11-19), not a Medium copy.
- Account feed `https://medium.com/feed/@yunwei356`: 200, 193,553 bytes, 10 items, newest `eBPF Tutorial by Example 11 …` (the 2026-12-18 story); the 12-profile title is absent.

## QA state

- Pre-publish: complete. `diff` against the source shows exactly the two added lines (H1 + blank). Artifact shape: 2 H1 (listing copy + content copy), 2 H2, 3 H3, 30 fence lines = 15 balanced pairs, no inline fences, 0 tables, 0 images, 0 Mermaid, 0 relative links. `publish.py` trial run: `title` = exact source H1, `content` = 18,574 characters / 2,311 words and still begins with the visible H1.
- Post-publish, channel 1 — public story DOM (`97ea55cf7fed`, visible browser, not Cloudflare-challenged this run): `<title>` `… | by yunwei37 | Dec, 2026 | Medium`, exactly one `h1` equal to the source H1, `link[rel=canonical]` = the story's own URL, 15 `pre`, body headings H2 1 / H3 5 (the 5 content headings are the source's 2 `##` + 3 `###`; the lone H2 is Medium's own "Get yunwei37's stories in your inbox" block), 0 tables, 0 leaked ``` fences, 1 `img` = the 32px subscription avatar so 0 content images, 2,297 words. Code fidelity: all 5 `#include <bpf/…>` angle-bracket lines present, `blazesym` ×4, `libbpf_rs` ×3, `fn main()` and `#ifndef __PROFILE_H_` present. All 15 captured `pre` blocks compare byte-equal to the 15 source fences after whitespace normalization — zero mismatches. Tags render `Ebpf` / `Linux` / `Tutorial`. External links present: `github.com/eunomia-bpf/bpf-developer-tutorial`, `…/tree/main/src/12-profile`, `rustwiki.org/en/cargo/getting-started/installation.html`, `eunomia.dev/tutorials/`, and the tail `> The original link of this article: https://eunomia.dev/tutorials/12-profile`.
- Post-publish, channel 2 — official feed `medium.com/feed/@yunwei356` (194,950 bytes, 10 items): the story is the newest item, `pubDate Sat, 19 Dec 2026 00:16:16 GMT` equal to the API `publishedAt`, categories `tutorial`/`ebpf`/`linux`, 15 `<pre>` pairs, 5 `<h4>`, 0 tables, no fence leak, only `<img>` = the 1×1 stat pixel, all five external link targets, 2,242 words. Token diff of the feed body against the artifact: ratio 0.9859 over 21 opcode groups, all mechanical — the H1 copies that serve as the title, `>` autolinks unwrapped, `>` list markers, and `<!-- -->` count 0. Angle-bracket text (`<v8::internal::PreParser>`, `<bpf/bpf_helpers.h>`, `Option<i32>`) disappears in the *feed* rendering only, because the feed emits `pre` bodies without `code` elements and the normalizer treats them as tags; the DOM channel proves the stored text is intact.

The feed lags: the first poll ~2.5 min after publish still listed the 2026-12-18 story, and the new item appeared only after a further 150 s, so an empty first poll proves nothing.
