# Medium draft record — eBPF Tutorial by Example 13 (tcpconnlat)

- Source: `docs/tutorials/13-tcpconnlat/README.md` (573 lines, 24,661 bytes, sha256 `707eec7f5819cbc505320b2f0994a4bd4dae51aeaa590e9e03439ce3747ecef9`)
- Canonical page: <https://eunomia.dev/tutorials/13-tcpconnlat/> (HTTP 200, self-canonical); `/zh/tutorials/13-tcpconnlat/` also 200 + self-canonical, H1 `eBPF入门开发实践教程十三：统计 TCP 连接延时，并使用 libbpf 在用户态处理数据`.
- Upload artifact: `draft/media/2026-12-20/13-tcpconnlat/medium-upload.md` (576 lines, 24,804 bytes, sha256 `10551d9268a06adf3cb64ac00117ce293a700b19aa079f0b35e15e1b4fb527c3`)
- Title (exact source H1): `eBPF Tutorial by Example 13: Statistics of TCP Connection Delay with libbpf`
- Subtitle: none (source has none)
- Tags: `ebpf`, `tutorial`, `linux` (Medium keeps at most three; the same set the account's two previous tutorial stories used, `medium-97ea55cf7fed` and `medium-24b869824e96`, and the set carried by the DEV copy `devto-45kc` apart from DEV's fourth tag `kernel`)
- Canonical relationship: not set — Medium is not configured for a canonical URL on this account; every ledger row carries `canonical_url: null`, and `publish.py` never sends the field. Consequence, re-confirmed on this story: the page self-canonicalizes and the eunomia.dev URL survives only as plain text in the body.
- Images: one, `tcpconnlat1.png` (source line 34), rewritten to `https://eunomia.dev/_content-assets/docs/tutorials/13-tcpconnlat/tcpconnlat1.png`; cover: none. Tables: none. Mermaid: none.
- External links kept from the source: `https://github.com/iovisor/bcc/blob/master/libbpf-tools/tcpconnlat.c`, `https://github.com/eunomia-bpf/bpf-developer-tutorial`, `https://github.com/eunomia-bpf/bpf-developer-tutorial/tree/main/src/13-tcpconnlat`, plus the autolink `https://eunomia.dev/tutorials/13-tcpconnlat` (repaired from the stale `13-tcpconnect`) and the image asset above.
- Source/project note: third item of the Medium tutorial gap. `docs/tutorials/13-tcpconnlat/README.md` had been syndicated to DEV since 2026-11-20 (`45kc`) with no Medium ledger row, which is what makes it a publication gap rather than an unsuitable-source decision. Sequence order decides the pick: `11-bootstrap` on 2026-12-18, `12-profile` on 2026-12-19, `13-tcpconnlat` now; `14-tcpstates` is next.

## Mechanical adaptations (the whole delta from the source)

Ten diff lines, five edits, and every one of the four content edits is the same repair the DEV copy `45kc` made on 2026-11-20 — so the Medium and DEV copies of tutorial 13 now say the same thing:

1. The H1 is duplicated (lines 3 and 5). `.github/publisher/publish.py::remove_title_from_content` moves the artifact's first H1 into the API `title` and sends the rest as `content`; the duplicate is the heading `content` carries, which is what fixes the "story with no visible title" defect class (`5001bb9afab6`, `d8c070b5bd42`).
2. Line 34: the relative `![tcpconnlat1](tcpconnlat1.png)` becomes the absolute `_content-assets` URL that the site itself serves (200, `image/png`), because Medium resolves relative paths against `medium.com/@yunwei356/tcpconnlat1.png`.
3. Line 209: the kernel comment opener fused as `/*".` becomes `/**`; the source's stray `".` is a sync artifact — `README.zh.md` has the clean opener.
4. Line 544: the build-output line fused as `BPF      .output/tcpconnlat.bpf.o".GEN-SKEL .output/tcpconnlat.skel.h` is split into its two real `make` lines.
5. Line 573: the closing link pointed at the stale slug `/tutorials/13-tcpconnect`; corrected to `/tutorials/13-tcpconnlat` (the target is 200 and self-canonical).

Plus the two fence labels that the artifact carries and the source lacks on those blocks, which is why the diff counts 576 - 573 = 3 added lines (2 for the duplicated H1, 1 for the split build-output line).

No rewriting, shortening, reordering, or translation.

## Duplicate checks (pre-publish, all three channels clean)

- `medium.json`: `docs/tutorials/13-tcpconnlat/README.md` absent from `confirmed_source_urls` (69 mappings, 68/128 tutorial coverage) and its title absent from `published` (13 rows).
- `published.md`: the exact title appears once, and that row is the DEV copy `devto-45kc` (2026-11-20), not a Medium copy.
- Account feed `https://medium.com/feed/@yunwei356`: 200, 197,624 bytes, 10 items, newest `eBPF Tutorial by Example 12 …` (the 2026-12-19 story); the 13-tcpconnlat title is absent.

## QA state

- Pre-publish: complete. Artifact shape: 2 H1 (listing copy + content copy), 5 H2, 3 H3, 20 fence lines = 10 balanced pairs with all language labels preserved, 0 tables, 1 image, 0 Mermaid, 0 relative links. The four `SEC(".maps")` occurrences and the prose phrase `"three-way handshake".` are source content, not fence damage.
- Post-publish, channel 1 — official feed `medium.com/feed/@yunwei356` (197,624 bytes, 10 items): the story is the newest item, `<title>` exact, `pubDate Sun, 20 Dec 2026 00:11:37 GMT` equal to the API `publishedAt`, categories `ebpf`/`tutorial`/`linux`, 8 `<h4>` for the source's 5 `##` + 3 `###`, 0 tables, 0 leaked fences, 3,049 words, 5 external links including the corrected `/tutorials/13-tcpconnlat` target, and **all 10 `<pre>` bodies byte-equal to the artifact's 10 fences** after `<br>`→newline and whitespace normalization — the strongest code-fidelity result of this series, because the feed keeps angle-bracket content (`struct task_struct *task`, `<bpf/bpf_helpers.h>`) that the 2026-12-19 run had to record as lost.
- Post-publish, channel 2 — the story page itself was **not** readable in the visible browser this run: three loads (two document reloads, waits of 6–8 s) all returned the Cloudflare "Just a moment…" interstitial (Ray `a6ca802778ab6e82`), while a plain HTTP fetch of the same URL serves the full server-rendered story. The challenge follows this client path, not the URL. No Ray-free DOM reading, so no rendered-heading count or clap/response baseline for `aac2a935ed41` — the next patrol should take it.
- Image: Medium fetched and re-hosted the diagram at `https://cdn-images-1.medium.com/max/1024/0*m7Hx6glyPO7Y6yGW.png` (301 → `/v2/resize:fit:1024/…`, then 200 `image/png`, 150,367 bytes), so no external hot-link remains; the story's only other `<img>` is the 1×1 stat pixel.
- API: `publishStatus: public`, `publishedAt 2026-12-20T00:11:37.823Z`, `canonicalUrl` empty, story id `aac2a935ed41`.

The feed lagged as it did on 2026-12-19: the first poll ~2.5 min after publish still listed the 2026-12-19 story, and the new item appeared only on a later poll, so an empty first poll proves nothing.
