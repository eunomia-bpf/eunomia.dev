# Medium publication record — eBPF Tutorial by Example 14 (tcpstates)

- Source: `docs/tutorials/14-tcpstates/README.md` (410 lines, 21,937 bytes, sha256 `efc6e60593d34df6680d68dbab6e1e5aa122be9d462d2b31416169cbdf542e9d`)
- Published story: <https://medium.com/@yunwei356/ebpf-tutorial-by-example-14-recording-tcp-connection-status-and-tcp-rtt-d9d3e3f9315f> (story id `d9d3e3f9315f`, `publishStatus: public`, `publishedAt 1797811865888` = `2026-12-21T00:11:05Z` = LA 2026-12-20 16:11:05 PST, tags `ebpf`/`linux`/`tutorial`, `canonicalUrl` empty = self-canonical)
- Channel: `publish-posts` workflow run `50698692371` (`platforms=medium`, `publish_count=1`, `draft_only=false`, head `3142e03c954`, `success`, job 4 minutes 7 seconds), queue emptied by bot commit `af819081363`.
- Upload artifact: `draft/media/2026-12-21/14-tcpstates/medium-upload.md` (414 lines, 22,009 bytes, sha256 `e408e733291335a51a0bc53eb66c3c872b2f6c3d431c9bdfc9788fac3f0ac685`)
- Canonical page: <https://eunomia.dev/tutorials/14-tcpstates/> (200, self-canonical, H1 exact, 5 H2 / 4 H3 / 9 `pre`); <https://eunomia.dev/zh/tutorials/14-tcpstates/> also 200 + self-canonical, H1 `eBPF入门实践教程十四：记录 TCP 连接状态与 TCP RTT`.
- Sequence: fourth item of the Medium tutorial gap — `11-bootstrap` 2026-12-18, `12-profile` 2026-12-19, `13-tcpconnlat` 2026-12-20, `14-tcpstates` now. The source has been on DEV since 2026-11-21 (`4ggl`) with no Medium ledger row, which is what makes it a gap rather than an unsuitable-source decision. `16-memleak` is next in sequence.

## Artifact construction (the whole delta from the source)

`medium-upload.md` is `draft/media/2026-11-21/14-tcpstates/devto.md` plus one edit — `diff` is exactly `2a3,4`, the duplicated H1 and its blank line. Against the source the delta is 22 diff lines: that H1 duplication plus the same six repairs the DEV copy `4ggl` made, so the Medium and DEV copies of tutorial 14 now say the same thing:

1. H1 duplicated at lines 1 and 3. `.github/publisher/publish.py` moves the artifact's first H1 into the API `title` and sends the rest as `content`; Medium does not render the `title` field in the body, so the duplicate is the heading the story body carries.
2. `README.md:49-50` — the `dports` map sits behind a fused inline fence (```` ```__type(key, __u16); ````), which closes the `c` block early and renders `dports` as prose; the artifact restores one `c` block.
3. `:176` — the paragraph opened with a stray closing backtick before `handle_event`.
4. `:252` — the standalone `Instructions:` heading was fused onto the previous sentence.
5. `:303-304` — two `tcpstates` output rows were wrapped in stray quotes (`225.794".` / `"ffff…`).
6. `:351-352` — the `ecli` help block ended `framework.".` and fused `See https://github.com/eunomia-bpf/eunomia-bpf …` onto the closing fence.
7. `:387` — the `256 -> 511` and `512 -> 1023` histogram rows were fused onto one line.

All seven are English-sync-source defects; `README.zh.md` is clean, and the same list appears in the DEV record. No rewriting, shortening, reordering, or translation. Images: none. Tables: none. Mermaid: none. Relative links: none — so no asset rewrite was needed.

## Duplicate checks (pre-publish, all three channels clean)

- `check_media_ledger.py --show-missing --platform medium --json`: `docs/tutorials/14-tcpstates/README.md` is the first tutorial in sequence among the 55 missing sources (25 of them tutorials).
- `medium.json`: absent from `published` (14 rows) and from `confirmed_source_urls` (70 mappings, 73/128 coverage).
- `published.md`: the exact title appears once, at line 339, and that row is the DEV copy `4ggl` (2026-11-21), not a Medium copy.
- Account feed <https://medium.com/feed/@yunwei356>: 200, 197,624 bytes, 10 items, newest `eBPF Tutorial by Example 13 …`; the 14-tcpstates title absent.

## QA state

- Pre-publish artifact shape: 2 H1 (listing copy + content copy), 5 H2, 4 H3, 18 fence lines = 9 balanced blocks with labels preserved, 0 tables, 0 images, 0 Mermaid, 0 relative links, 0 leaked inline fences. The five `SEC(".maps")` occurrences are C content, not fence damage.
- Post-publish, channel 1 — official feed <https://medium.com/feed/@yunwei356> (`lastBuildDate Mon, 21 Dec 2026 00:20:48 GMT`, 10 items): the story is the newest item, `<title>` exact, `pubDate Mon, 21 Dec 2026 00:11:05 GMT` equal to the API `publishedAt` to the second, categories `ebpf`/`linux`/`tutorial`, **9 `<pre>` bodies equal to the artifact's 9 fences after `<br>`→whitespace and whitespace normalization, 0 mismatches**, 9 `<h4>` for the source's 5 `##` + 4 `###` (equal with code-span markup and `&nbsp;` normalized), 0 tables, 0 leaked ```` ``` ````, 1 `<img>` = the `medium.com/_/stat` 1×1 pixel, 2,680 words, 7 distinct outbound links. The prose-vs-source token comparison has 55 diff groups, every one mechanical (heading text the extractor had stripped, list markers `1.`/`-` that Medium renders as HTML list markup, `<https://…>` autolink brackets, the trailing `>` blockquote rendered as a paragraph).
- Post-publish, channel 2 — the story page was **not** readable this run: three visible-browser loads (waits 12–20 s) all returned the Cloudflare "Just a moment…" interstitial (Rays `a6d2b4baf9ae4809`, `a6d2b53adee24809`, `a6d2b5be0db64809`), and unlike 2026-12-20 a plain HTTP fetch of the same URL also returned 403 `Attention Required!`. So this run has no rendered DOM, no clap/response baseline for `d9d3e3f9315f`, and the feed carried the body QA. The two earlier stories (`aac2a935ed41`, `97ea55cf7fed`) also still have no counter baseline.
- Outbound links: all seven answer 200 — `/tutorials/`, `/tutorials/14-tcpstates`, `bpf-developer-tutorial`, `…/tree/main/src/14-tcpstates`, `bcc/libbpf-tools/tcpstates.bpf.c`, `bcc/tools/tcprtt.py`, `bcc/tools/tcpstates_example.txt`.
- Method caution for the next run: convert `<br>` to whitespace before comparing `<pre>` bodies. Comparing with newline-only normalization reports 6 of 9 blocks as mismatched — the feed puts each code line in a separate element, so the newlines are not literal characters. A "0 pairs" result also means the block list was empty, not that fidelity passed; assert the counts before trusting the mismatch count.
- Live source-render defects (unchanged, same class as tutorials 4/8/11/13): <https://eunomia.dev/tutorials/14-tcpstates/> still renders `__type (key, __u16); … } dports SEC(".maps")` outside its code block, `225.794".`, `Built with eunomia-bpf framework.". ```See https://…` and `…RTT data.Instructions:`. `docs/tutorials/**` is synced from `eunomia-bpf/bpf-developer-tutorial`, which is not checked out here, so the fix belongs upstream; per the 4/8/11/13/15 precedent only the upload artifact is repaired.
- Feed lag, again: the polls ~2 and ~3 minutes after publish still listed tutorial 13; the new item appeared only by the ~10-minute poll. An empty early poll proves nothing.
