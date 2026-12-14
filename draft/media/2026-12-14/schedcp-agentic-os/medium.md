# Medium 发布记录：schedcp-agentic-os（2026-12-14）

- 源文：`docs/blog/posts/schedcp-agentic-os.md`（72 行 / 13,767 字节，`date: 2026-07-10`，
  `slug: schedcp-agentic-linux-scheduler`）。
  规范页：`https://eunomia.dev/blog/2026/07/10/schedcp-agentic-linux-scheduler/`（斜杠分段日期路由 + front matter slug）。
- 上传稿：`draft/media/2026-12-14/schedcp-agentic-os/medium-upload.md`（74 行 / 13,895 字节）。
  与源文只有两处机械差异：
  1. 第 9 行重复一次 H1 —— `publish.py` 的 `prepare_post` 把首个 H1 取作 API `title` 并从 `content` 剥掉，
     而 Medium 不在正文渲染 `title` 字段，所以正文需要保留一个可见标题。
  2. 第 31 行图片 `imgs/schedcp-design.png` 改为
     `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/schedcp-design.png`
     （发布前实测 200，`image/png`，181,486 字节）。
- 标题：`Can an AI Agent Tune the Linux Scheduler? Inside SchedCP and sched-agent`（与源文逐字一致，不加站点后缀）。
- 标签（Medium 只取前三个）：`ebpf`、`linux`、`ai`。
- canonical：本仓库 `publish.py` 不发送 `canonical_url`，因此预期 `canonicalUrl` 为空（自指），
  与同账号其余 API 发布一致；设置 canonical 需登录编辑器会话，本地无 `MEDIUM_API_KEY`。
- 查重（发布前三重）：`platforms/medium.json` 的 `published` 明细与 `confirmed_source_urls` 都无该源；
  `published.md` 里该精确标题只有 DEV 的 `devto-4cj0` 一行；账号官方 RSS
  `medium.com/feed/@yunwei356`（200）10 条条目覆盖 2026-07-15..12-13，无 SchedCP 标题。
- 结构基线：6 个正文 `##`、0 代码围栏、0 表格、0 Mermaid、1 张图片、4 条 References 外链
  （arXiv 2509.01245、`github.com/eunomia-bpf/schedcp`、`docs.kernel.org/scheduler/sched-ext.html`、
  `modelcontextprotocol.io`）。因此 `5001bb9afab6`（裸 Mermaid）与 `d8c070b5bd42`（表格散文本 + 死相对论文链接）
  两类 API 导入缺陷对本篇不适用。
- 发布通道：`publish-posts` workflow（`platforms=medium`、`publish_count=1`、`draft_only=false`），
  本地 `MEDIUM_API_KEY` 缺席，secret-backed workflow 是唯一 Medium 通道。

## 发布结果与正文核对（发布后）

- 发布：`publish-posts` workflow run `49182794490`（job 17 s，runner 立即领取），`posts_queue.txt` 行
  `{"path": "draft/media/2026-12-14/schedcp-agentic-os/medium-upload.md", "tags": ["ebpf","linux","ai"]}`
  由提交 `4ab16d6118e` 触发；workflow 成功后由机器人提交 `209dd502c4d` 清空队列。
- 结果：story id `0f0a7e11dd73`，`publishStatus: public`，`canonicalUrl: ""`（自指，符合预期），
  标签 `ai` / `linux` / `ebpf`，`publishedAt = 2026-12-14T00:09:04Z`（LA 2026-12-13 16:09:04 PST）。
  公开地址 <https://medium.com/@yunwei356/can-an-ai-agent-tune-the-linux-scheduler-inside-schedcp-and-sched-agent-0f0a7e11dd73>。
- 正文核对走官方 RSS（`medium.com/feed/@yunwei356`，200 无拦截；发布后约 7 分钟出现该条目）：
  标题逐字一致，`pubDate` 与 API 时间戳相同，分类 `ai`/`linux`/`ebpf`；正文 1,821 词对比送出 1,830 词，
  字符相似度 0.9914，39 处差异全部是已知机械变换（两个 H1 都被取作 story 标题、`<!-- more -->` 被丢弃、
  ASCII 引号改排版引号、行内 `code` 之后多出空格）。6 个 `<h4>` 对应源文 6 个 `##`；`<pre>` 0、表格 0、
  Mermaid 残留 0，与结构基线一致。图片重托管为 `cdn-images-1.medium.com/max/788/0*R2vQRLHIRt7vJ7K3.png`
  （需跟随重定向；200 `image/png`，788x600 / 149,697 字节，源图同为 788x600 / 181,486 字节），alt 文本保留。
  4 条 References 外链全部 200。
- 未完成的一项：可见页面 DOM 层面的标题复核。本轮 medium.com 的每一次文档加载（新 story 四次、
  `5001bb9afab6` 与 `59aff1cc69a5` 各一次）都停在 Cloudflare `Just a moment...`，Ray
  `a698fef4fa7d6803`、`a698ff413bda6803`、`a698ffa01f7c6803`、`a698ffff2aba6803`、`a69906ed9fb66803`、
  `a6990746ec656803`，Turnstile 复选框从未渲染，因此无控件可点。与 2026-12-13 相同，属间歇拦截，
  不是修复闸门；标题可见性以 RSS 条目与 API 创建记录为准，DOM 复核保持未闭合。
