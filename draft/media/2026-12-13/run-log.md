# 2026-12-13 内容巡检

- 模式：手动巡检（用户调用 `eunomia-content-patrol` 逐条执行），`2026-12-13T00:01–02:20Z`（+08 12-13 08:01–10:20）= LA `2026-12-12 16:01–18:20 PST`。
- 子技能：`eunomia-social-radar`（本日 checkpoint 已写入 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-13`，此处不复制）、`medium-publisher`（发布 + 正文对账 + ledger）。

## 发布

- 发布一条 Medium：`docs/blog/posts/ai-lean-proof-checking-cost.md` -> <https://medium.com/@yunwei356/ai-now-writes-lean-proofs-faster-than-lean-can-check-them-7c5f45691ebd>（story id `7c5f45691ebd`，`2026-12-13T01:19:55Z` = LA `2026-12-12 17:19:55 PST` = +08 12-13 09:19:55，tag `programming`/`ai`/`formal-verification`，`publishStatus: public`，`canonicalUrl: ""`）。由 `publish-posts` workflow run 49050271783（`platforms=medium`、`publish_count=1`、`draft_only=false`）完成，准备稿 `draft/media/2026-12-13/ai-lean-proof-checking-cost/medium-upload.md`，发布记录同目录 `medium.md`。
- 授权依据：任务不是 `排队` 行。本轮队列只有 23 条知乎 `排队` 行且知乎平台级 `阻塞`；`draft/plan/README.zh.md` 规定「Medium 和 DEV 只处理 ledger 确认缺失的英文长文」，而 `not-published.md` 明确写着该源「its Medium copy is still unpublished」，`check_media_ledger.py --show-missing --platform medium` 也列出它。先例：2026-10-31 Medium 行（队列里就标注「巡检补入」）与 2026-12-12 DEV tutorial 缺口。发布前三重查重：`medium.json` 的 `published` 与 `confirmed_source_urls` 都无该 `source_path`；`published.md` 中该精确标题只有一行且是 DEV 的 `devto-51mh`；公开网络检索该精确标题只命中 eunomia.dev/DEV/LinkedIn/X，无 medium.com 副本。
- 额度口径：`2026-12-13T01:19:55Z` = LA `2026-12-12 17:19:55 PST`，用掉 **LA 12-12 正常额度**（当日此前无其它发布）。LA 12-01 补发缺口仍 1 条待核销：Medium 同日不重复发布，其余平台本轮全部不可执行（知乎/掘金/DEV/LinkedIn/X 掉登录，HN/Lobsters/小红书覆盖 0 且无 `排队` 行）。
- 准备稿构成：源文（69 行 / 8,468 字节，`date: 2026-11-06`）逐字副本 + 三处机械改动——(1) 重复一次 H1（第 7–8 行）；(2) 第 21 行图片改绝对地址 `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/ai-lean-checking-fig1.png`（发布前实测 200，`image/png`，340,748 字节）；(3) 第 69 行 `../../papers/proofserve.pdf` 改为 `https://eunomia.dev/_content-assets/docs/papers/proofserve.pdf`（实测 200，`application/pdf`，285,894 字节；未加前缀的 `/papers/proofserve.pdf` 是 404）。本源文 0 表格、0 Mermaid、1 个 ` ```lean ` 围栏、1 张图，因此 `5001bb9afab6`/`d8c070b5bd42` 那两类 API 导入缺陷不适用。
- 重复 H1 的机制与本轮观察：`.github/publisher/publish.py` 的 `prepare_post` 把 artifact 的第一个 H1 取作 API `title` 并从 `content` 中删掉（`publish.py:195-196`），而 Medium 的 `title` 字段不在正文渲染——这正是 `5001bb9afab6`/`d8c070b5bd42`「无可见标题」缺陷的成因，所以重复一次 H1 才能让 `content` 仍带一个标题。本地 dry-run 证实：`TITLE` 为精确源标题、`content` 以 1 个 H1 开头（8,273 字符 / 1,392 词）。本轮观察：存储正文里两个 H1 副本都不再出现（该账号 10 篇帖子的 feed 正文一律不含标题文本，属常态，不能用它判断标题是否可见），因此「页面标题块是否渲染」只能由公开页确认，而公开页本轮被验证墙挡住——该确认项保持未闭合。
- 正文对账（发布后，渠道 = 官方 RSS）：`medium.com/feed/@yunwei356` 返回 200 且不带验证墙（`/format=json` 与故事页 HTML 均 403），本篇是最新条目：精确标题、pubDate `Sun, 13 Dec 2026 01:19:55 GMT`、三个 tag 与 API 记录一致。正文 1,419 词 vs 准备稿正文 1,441 词，`difflib` token 序列相似比 **0.9860**，差异只有两类且都是机械的：两个 H1 副本不再出现在正文（Medium 取其一为故事标题）、ASCII `'` 变排版 `’`。渲染形状：7 个正文标题（feed 里为 `<h4>`，对应源文 7 个 `##`，与同账号其它帖一致）、1 个 `<pre>`（`theorem squares_mod_7 : ∀ n < 1000, n * n % 7 ∈ [0, 1, 2, 4] := by decide +kernel`）、0 表格、无 `<!--` 残留（`<!-- more -->` 被导入丢弃）。图片已由 Medium 转存 `https://cdn-images-1.medium.com/max/1024/0*NMwZ7wuz5gDIDKd3.png`（200，png，1024x644 / 278,507 字节；源图 1540x968 / 340,748 字节，alt 文本完整保留）。5 条外链：Cerebras、SemiAnalysis、`github.com/yunwei37/proofserve`、其 `releases/tag/v0.1.0`、绝对地址 `proofserve.pdf`（改写后的 PDF 链接已是绝对地址，避免了 `d8c070b5bd42` 的死链）。

## 真实异常与处置

- **Medium 页面 DOM 级 QA 未获得（本轮唯一未闭合项）**：可见 Chrome（CDP 9222，`Chrome/146.0.7680.173`，起始即健康）对 medium.com 的六次文档载入全部停在 Cloudflare `Just a moment...` / `Performing security verification`：故事页 4 次（Rays `a6912ebf9e77e34e`、`a691314aee71e34e`、`a69136289c9ee34e`、`a69142462938e34e`）、`medium.com/` 首页停留 35 s 后仍为验证页（`a69143c1bb89e34e`）、再次重试（`a69157f1fc25e34e`）。页内始终没有 Turnstile 勾选框或 iframe 渲染出来（`document.querySelectorAll('iframe')` 为空、无 `input[type=checkbox]`），因此无可点击对象。承 12-08/12-12、逆 12-11（当天该 profile 可直接载入故事页），属间歇性拦截而非新的永久故障。处置：正文对账改走官方 RSS（已完整、可复核），DOM 层对可见标题的复核记为待办；标签 `qa3` 已在 QA 后释放。
- 发布与队列清理均正常：workflow run 49050271783 exit 0，API 返回 `success: true`，清空队列的 push 成功落地为 `7ae43e60ce2 Published post and updated queue [skip ci]`，`posts_queue.txt` 已空，**未**出现 12-12 的 `(fetch first)` 拒绝。队列行由本地提交 `fe56c7ddb16` 推入、由 workflow 自行清除，未做二次 dispatch。
- Medium 三项编辑器侧缺陷本轮仍只能记录、不能处理（全部需登录编辑器会话，本地无 `MEDIUM_API_KEY`）：`5001bb9afab6` 裸 Mermaid `flowchart TD` + canonical 自指、`59aff1cc69a5` 改版前正文 + 表格散文本 + 死相对链接、`d8c070b5bd42` 表格散文本 + 死相对论文链接。本篇 `canonicalUrl` 同样为空（`publish.py` 不发送 `canonical_url`），要设 canonical 也需编辑器会话。
- 工具层两条可复用教训：(1) `read` 工具回显带日期段的 URL 时会把 `/` 显示成 `-`（`/blog/2026/11/06/...` 看上去像 `/blog/2026-11-06/...`），据此判断会得到假的 404——本轮一度误报，随后用 `curl`/`grep -o` 重新取证：斜杠分段式 200、短横合并式 404（站点只生成 `/blog/<年>/<月>/<日>/<slug>/`，`sitemap.xml` 亦如此）。同类误判 2026-11-01、2026-12-11 已各发生过一次。(2) `eval` 单元默认 30 s 超时，任何「载入后等待 N 秒」的浏览器 settle 循环必须显式给 `timeout: 150`/`240`。
- 会话状态：知乎 `/creator` 落 `/signin?next=%2Fcreator`、cookie 仅匿名标识，无 `z_c0`（23 条任务平台级 `阻塞`）；掘金 `/creator/home` 落回站点根；DEV `/dashboard` 落 `/magic_links/new`（本地无 `DEV_TO_API_KEY`）；LinkedIn `/feed` 落 `/authwall`；X 无 `auth_token`。全部登录均为用户的动作，巡检不做登录。

## Ledger

- `platforms/medium.json`：`last_checked` 2026-11-07 -> 2026-12-13；`published` 新增 `medium-7c5f45691ebd`（`status: confirmed`、`canonical_url: null`、`source_path`、tags、`checked_via: medium_api_publish_then_official_rss_feed_check`）；`confirmed_source_urls` 新增 `docs/blog/posts/ai-lean-proof-checking-cost.md`；`browser_observations` 新增 12-13 条目（记录验证墙拦截与 RSS 作为可靠读取渠道）。
- `sources.json` 的 `last_checked`、`published.md`/`not-published.md` 的 `Last checked`、`.github/publisher/media/README.md:3` 一并推进到 2026-12-13（checker 要求汇总日期不早于任一平台的 `last_checked`）。`published.md` 的 Medium 段新增本篇（LF 保持）；`not-published.md` 的 2026-11-08 那条由「其 Medium 副本仍未发布」改写为「Medium 副本已于 2026-12-13 发布、两平台均不再 pending」（CRLF 保持）。
- 覆盖度：Medium 68 -> 69/128（`published` 明细 9 -> 10 条、`confirmed_source_urls` 65 -> 66 条，checker 合并计为 76 条 confirmed entries）；DEV 88/128、知乎 68/112、掘金 78/112、X 5/128、LinkedIn 11/128 不变。`python3 .github/publisher/media/check_media_ledger.py` exit 0。
- `draft/plan/publishing-queue.zh.md`：新增 `### 2026-12-13 排期（LA 时区）`、更新时间 -> 2026-12-13、「当前状态」新增本篇已核定行、剩余队列一行补上 Medium 的处理口径与下一个缺口。23 条知乎任务保持 `阻塞`（平台会话未恢复，不改其状态）。
- `.agents/skills/medium-publisher/SKILL.md`：Draft Preparation 第 6 条补两条机制——`publish.py` 会把首个 H1 取作 `title` 并从 `content` 剥掉、Medium 的 Markdown 导入会把与标题重复的首个正文 H1 从存储正文里去掉，因此上传 artifact 需重复 H1 且必须在公开页确认标题可见；并记录 RSS feed 为验证墙期间的正文对账渠道。

## 下一步

1. 下一个 Medium 缺口：`docs/blog/posts/schedcp-agentic-os.md`（`not-published.md` 记录其 Medium 副本仍缺）。已知准备要点：72 行 / 13,767 字节、`<!-- more -->` 在第 13 行、第 29 行单图 `imgs/schedcp-design.png`（站点资产 `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/schedcp-design.png` 实测 200，png，181,486 字节）、0 表格、0 Mermaid；其 front matter slug 是 `schedcp-agentic-linux-scheduler`，因此站点页要用斜杠分段日期路由加该 slug，短横形式与 slug 不同的路径会 404。
2. 知乎登录恢复后从首条 `排队` 任务继续（`docs/blog/posts/agentcgroup-characterization.zh.md`，沿用 `draft/media/2026-09-02/agentcgroup-characterization/zhihu.md`）。
3. Medium 三项编辑器缺陷（裸 Mermaid、改版前正文、表格散文本 + 死相对链接）与本篇的 `canonical_url` 都需用户在该可见 profile 登录 Medium 后由编辑器处理；X 账号侧指标需 X 登录。
4. radar 确认的源侧缺陷（`docs/tutorials/xpu/flamegraph/README.md:713-714` 两条 NVIDIA 链接 404，站点规范页仍渲染它们）属源文修复范围，不属巡检写权限，留待源文改动。
5. 定时 `publish-posts` 下次周二 12-15 运行；`posts_queue.txt` 已空、DEV 无候选，空转无影响。
