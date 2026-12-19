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
- Post-publish public-page QA: pending — see `draft/media/2026-12-19/run-log.md`. Check the public story DOM (title, canonical, 15 `pre`) and fall back to the account feed if the page is Cloudflare-challenged; the feed takes minutes to carry a new story, so an empty first poll proves nothing.
