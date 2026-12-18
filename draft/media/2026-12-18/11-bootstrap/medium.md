# Medium draft record — eBPF Tutorial by Example 11 (bootstrap)

- Source: `docs/tutorials/11-bootstrap/README.md` (635 lines, 22,629 bytes, sha256 `5d2…` site source of record)
- Canonical page: <https://eunomia.dev/tutorials/11-bootstrap/> (HTTP 200, self-canonical, 1 h1 / 7 h2 / 2 h3 / 19 `pre`)
- Upload artifact: `draft/media/2026-12-18/11-bootstrap/medium-upload.md` (22,733 bytes, sha256 `0a12f21de1d6`)
- Title (exact source H1): `eBPF Tutorial by Example 11: Develop User-Space Programs with libbpf and Trace exec() and exit()`
- Subtitle: none (source has none)
- Tags: `ebpf`, `linux`, `tutorial` (Medium keeps at most three; matches the account's tutorial precedent `medium-defc728e227e`, `medium-01f2a8c5fb49`, `medium-46a312704a2c`)
- Canonical relationship: not set — Medium is not configured for a canonical URL here, and the account's ledger rows all carry `canonical_url: null`.
- Images: none in source; cover: none.
- GitHub links kept from the source: `https://github.com/eunomia-bpf/bpf-developer-tutorial/tree/main/src/11-bootstrap`, `https://github.com/libbpf/libbpf-bootstrap`, `https://nakryiko.com/posts/libbpf-bootstrap/`.
- Source/project note: first item of the Medium tutorial gap found by the 2026-12-18 patrol — 23 tutorial READMEs have no Medium ledger row; 22 of them are already syndicated on DEV, which is what makes the gap a publication gap and not an unsuitable-source decision. Sequence order decides the pick; `docs/tutorials/18-further-reading/README.md` is the only one not on DEV and is a directory index, not an article, so it stays unpublishable.

## Mechanical adaptations (the whole delta from the source)

Identical to the DEV artifact of 2026-11-18 (`draft/media/2026-11-18/11-bootstrap/devto.md`, article `2mci`), plus the H1 duplication this platform needs:

1. Line 125 `if (start_ts)duration_ns = bpf_ktime_get_ns() - *start_ts;` split into two lines — the fused form is an English-source defect; `README.zh.md:123-124` has the two-line form.
2. Line 269 `e->duration_ns = duration_ns;``` ` → trailing inline fence removed. Left in place the inline fence closes the opening ` ```c ` of the next block, so nine code lines and the blocks after them render as prose. The defect is live on the deployed page: `https://eunomia.dev/tutorials/11-bootstrap/` carries `duration_ns;```</span>` inside a `<pre>` at byte 82382.
3. Line 617 stray `"`.` after the sample output line removed.
4. The H1 is duplicated (lines 3–4). `.github/publisher/publish.py::remove_title_from_content` moves the artifact's first H1 into the API `title` and sends the rest as `content`; the duplicate is the heading `content` carries.

No rewriting, shortening, reordering, or translation. Tables: none in source. Mermaid: none.

## QA state

- Pre-publish: complete. Artifact diffed against the source — exactly the four deltas above; fence count 38 (balanced, 19 pairs); 2 H1 (listing copy + content copy), 7 H2, 2 H3; no images to break; all links already absolute.
- Post-publish public-page QA: pending — see `draft/media/2026-12-18/run-log.md`. The Medium page DOM may be Cloudflare-challenged, in which case QA falls back to `https://medium.com/feed/@yunwei356` (the account's feed is the check that worked for `0f0a7e11dd73` on 2026-12-14; the feed takes minutes to carry a new story, so an empty first poll proves nothing).
