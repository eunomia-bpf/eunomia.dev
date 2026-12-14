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
