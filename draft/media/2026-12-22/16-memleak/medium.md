# Medium publication record — eBPF Tutorial by Example 16 (memleak)

- Source: `docs/tutorials/16-memleak/README.md` (480 lines, 32,156 bytes, sha256 `92ed7af0e21220cbe59fd6433bbfd360d503c99a50dbec452915a23a995937aa`)
- Published story: <https://medium.com/@yunwei356/ebpf-tutorial-by-example-16-monitoring-memory-leaks-ff9bdd9268f3> (story id `ff9bdd9268f3`, `publishStatus: public`, `publishedAt 1797898289867` = `2026-12-22T00:11:29.867Z` = LA 2026-12-21 16:11:29 PST, tags `ebpf`/`linux`/`tutorial`, `canonicalUrl` empty = self-canonical)
- Channel: `publish-posts` workflow run `50932480778` (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `397f4c93b0c`, `success`, job ~19 seconds), queue emptied by bot commit `0cfd2a92618`.
- Upload artifact: `draft/media/2026-12-22/16-memleak/medium-upload.md` (486 lines, 32,216 bytes, sha256 `d220a85d532fcf38ae0e9cd06c5d9b00c9d9914ee42ec19f411d86332e3d6757`)
- Canonical page: <https://eunomia.dev/tutorials/16-memleak/> (200, self-canonical, H1 exact, 8 H2 / 2 H3 / 13 `pre`, 0 tables, 0 article images); <https://eunomia.dev/zh/tutorials/16-memleak/> also 200.
- Sequence: fifth item of the Medium tutorial gap — `11-bootstrap` 2026-12-18, `12-profile` 2026-12-19, `13-tcpconnlat` 2026-12-20, `14-tcpstates` 2026-12-21, `16-memleak` now. The source has been on DEV since 2024-01-20 (`1j3b`, article 1736317) with no Medium ledger row, which is what makes it a gap rather than an unsuitable-source decision. `17-biopattern` is next in sequence.

## Artifact construction (the whole delta from the source)

`medium-upload.md` is the source plus three edits; `diff` against the source is 3 hunks and nothing else:

1. H1 duplicated at lines 1 and 3 (`diff` = `2a3,4`). `.github/publisher/publish.py` moves the artifact's first H1 into the API `title` and sends the rest as `content`; Medium does not render the `title` field in the body, so the duplicate is the heading the story body carries.
2. `README.md:45` — one paragraph runs `...which memory blocks have been allocated but not deallocated.For commonly used memory allocation functions in user space...`; the artifact closes the paragraph after `deallocated.` and starts `For commonly used...` as its own. `README.zh.md` keeps these as two paragraphs (`:45`/`:47`).
3. `README.md:297` — `...used to update the statistics data for memory allocations.First, the function tries...`; split the same way, matching `README.zh.md:298`/`:300`.

Both fusions are English-sync-source defects, not Medium defects: the live page renders `deallocated.For` and `allocations.First` verbatim (verified in the fetched HTML at 00:07Z, before publishing). Unlike tutorials 13/14 there was no DEV repair set to copy — DEV's 2024 copy (`1j3b`, article 1736317, body 30,547 bytes against the source's 32,156) carries both fusions and predates three newer source sections: the `> The complete source code:` line, the blazesym v0.2.0 paragraph, and the whole `## Testing memleak` section. So this Medium copy is the first English copy of tutorial 16 with these two splits. No rewriting, shortening, reordering, or translation. Images: none. Tables: none. Mermaid: none. Relative links: none — the six URLs in the file are all absolute, so no asset rewrite was needed. The six `$` occurrences are shell prompts inside code blocks, not math.

## Duplicate checks (pre-publish, all three channels clean)

- `check_media_ledger.py --show-missing --platform medium --json`: `docs/tutorials/16-memleak/README.md` is the first tutorial in sequence among the 54 missing sources (24 of them tutorials).
- `medium.json`: absent from `published` (15 rows) and from `confirmed_source_urls` (71 mappings, 74/128 coverage).
- `published.md`: the only two `16-memleak` rows are the Chinese Zhihu (`zhuanlan.zhihu.com/p/634323043`) and Juejin (`7240351482255605821`) copies of `README.zh.md`; no English Medium row. No stale `confirmed since 2023` claim exists for this source, so the 12-19/12-20/12-21 snapshot-correction class did not recur here.
- Account feed <https://medium.com/feed/@yunwei356> before the publish: 200, 198,879 bytes, 10 items, newest `eBPF Tutorial by Example 14 …`; the tutorial-16 title absent.

## QA state

- Pre-publish artifact shape: 2 prose H1 (listing copy + content copy), 8 H2, 2 H3, 26 fence lines = 13 balanced blocks with labels preserved, 0 tables, 0 images, 0 Mermaid, 0 relative links, 0 leaked inline fences, 0 remaining `[a-z][.!?][A-Z]` fusions. The six `SEC(".maps")` occurrences are C content, not fence damage.
- Post-publish, channel 1 — the visible browser rendered the story this run (three loads, 12–14 s waits, no interstitial): `document.title` `eBPF Tutorial by Example 16: Monitoring Memory Leaks | by yunwei37 | Dec, 2026 | Medium`, `h1` exact, 13 `pre`, 10 headings (8 `##` + 2 `###`), 0 tables, the only `img` is the 32 px author avatar, 4,390 words in the article element, 75 paragraphs, and both repaired boundaries appear as separate `<p>` elements (`…but not deallocated.` / `For commonly used memory allocation functions in user space,` and a standalone `First, the function tries to find…`). `link[rel=canonical]` and `og:url` both equal the story URL.
- Post-publish, channel 2 — official feed <https://medium.com/feed/@yunwei356> (`lastBuildDate Tue, 22 Dec 2026 00:13:44 GMT`, 10 items, i.e. it had already carried the story by the ~2-minute poll, faster than the ~10-minute lag recorded on 12-21): newest item, `<title>` exact, `pubDate Tue, 22 Dec 2026 00:11:29 GMT` equal to the API `publishedAt` to the second, categories `ebpf`/`linux`/`tutorial`, **13 `<pre>` bodies equal to the artifact's 13 fences after `<br>`→newline and whitespace normalization, 0 mismatches**, 10 `<h4>` for the source's 8 `##` + 2 `###`, 0 tables, 0 leaked ```` ``` ````, 1 `<img>` = the `medium.com/_/stat` pixel, 6 distinct outbound links.
- Outbound links: all six answer 200 — `/tutorials/`, `/tutorials/16-memleak`, `bpf-developer-tutorial`, `…/tree/main/src/16-memleak`, `eunomia-bpf/bpftime`, `bcc/libbpf-tools/memleak.c`.
- Client path inverted against the last two runs: today the browser rendered the story and a plain fetch returned 403 `Attention Required!`; on 2026-12-20 the browser was challenged while the fetch served full SSR; on 2026-12-21 both were blocked. Conclusion kept in `platforms/medium.json`: the interstitial is per-path and per-session, and a challenge on one path says nothing about the story.
- Counter baseline still open: a signed-out reader sees a `responses` button with no number and no clap count, so `ff9bdd9268f3` starts without one, as do `d9d3e3f9315f`, `aac2a935ed41` and `97ea55cf7fed`.
- Source-render defects left alone (same class as tutorials 4/8/11/13/14): <https://eunomia.dev/tutorials/16-memleak/> still renders both fused sentences. `docs/tutorials/**` is synced from `eunomia-bpf/bpf-developer-tutorial`, which is not checked out here, so the fix belongs upstream; per precedent only the upload artifact is repaired.
