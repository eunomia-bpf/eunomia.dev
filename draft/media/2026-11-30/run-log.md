# 2026-11-30 内容巡检运行日志

运行日按 +08 计（UTC `2026-11-30T00:00Z` 起，LA 2026-11-29 16:00 PST）。本次巡检完成**一条 DEV 发布**；队列里 23 条知乎任务仍是平台级 `阻塞`。补发缺口 0。

## 运行前状态

- CDP 9222 直接可用（`Chrome/146.0.7680.31`），supervisor 无需重启。
- 本地 `main` 落后 `origin/main` 1 个提交，rebase 后再动手。
- 仓库根目录的 `core.*` 与 `profile.html` 仍未跟踪，未纳入提交。
- `check_media_ledger.py` 改动前退出 0（DEV 83/128，114 条 confirmed），改动后退出 0（DEV 84/128，116 条 confirmed）。

## 任务选择

- 队列顶部 23 条 `排队` 任务全部是知乎；可见 Chrome `https://www.zhihu.com/creator` 仍落 `/signin?next=%2Fcreator`，平台级 `阻塞`，未消耗额度。
- 掘金 `/creator/home` 落回 `https://juejin.cn/`（标题仍为创作者中心，但未登录）；Medium `/me/stories` 显示 `Sign up`/`Sign in` 且 `No stories in draft.`，`MEDIUM_API_KEY` 仍不存在；LinkedIn `/in/yunwei37` 落 `/authwall`；DEV web 会话也掉登录，secret-backed workflow 仍是唯一 DEV 通道。X `@yunwei37` 已登录（1,788 -> 1,793 posts）。
- 按"历史回补默认只处理 tutorial"取教程序列中最早的 DEV 缺口 `37-uprobe-rust`（`devto.json` 明细行与 `confirmed_source_urls` 都没有它）。发布前用 DEV 公开 API 复查账号 89 篇、标题含 `uprobe`/`rust` 的英文副本为 0（`5-uprobe-bashreadline`、`31-goroutine`、`38-btf-uprobe` 都是别的源）；站点 `/tutorials/37-uprobe-rust/` 与 `/zh/tutorials/37-uprobe-rust/` 均 200。

## 准备稿

`draft/media/2026-11-30/37-uprobe-rust/devto.md` 只改两处链接目标（`README.md:15-16`）：

- `../30-sslsniff/README.md` -> `https://eunomia.dev/tutorials/30-sslsniff/`
- `../31-goroutine/README.md` -> `https://eunomia.dev/tutorials/31-goroutine/`

两处目标均 200；DEV 不解析这种仓库相对路径，不改就是死链。其余 7,652 字节不变：1 个 H1、5 个正文 H2、0 个 H3、0 个 H4、9 个围栏全部带语言标签（2 `rust`、7 `console`）、0 图片、0 表格、无行内围栏粘连、无重复段落、无缺分号。上游 `bpf-developer-tutorial` 的 `src/37-uprobe-rust/README.md` 与本地英文源 `diff` 为空。

## 发布事实

- 路径：`.github/publisher/posts_queue.txt`（1 条，字段 `path`/`tags`）-> commit `f6c4e24313b` 推送 `main` -> `gh workflow run publish-posts.yml -f platforms=devto -f publish_count=1 -f draft_only=false`。run 46327201635 在 `2026-11-30T00:47:03Z` 公开：<https://dev.to/yunwei37/ebpf-practice-tracing-user-space-rust-applications-with-uprobe-4eom>，article id 5147628，tag `ebpf`/`linux`/`tutorial`/`kernel`，reading_time 5，0 反应 0 评论。workflow 随后自行推送 `65574035274` 清空队列。
- 正文对账：公开 `body_markdown` 与准备稿去首个 H1 后**逐字相同**（7,620 字符）。
- 结构对账（可见页 DOM）：1 个精确标题 h1、5 个正文 H2（`Uprobe`、`Rust`、`Simplest example: Symbol name mangling`、`Tracing function calls with multiple invocations and getting return values`、`References`）、0 个 H3、0 个 H4、9 个 `pre`（`highlight rust` x2 + `highlight console` x7，标签保留）、0 正文图片、0 表格、0 泄漏围栏、4 个 tag 芯片、`Top comments (0)`、两处改写链接均指向 eunomia.dev、结尾完整。
- 额度：发布时刻 `2026-11-30T00:47:03Z` = LA `2026-11-29 16:47 PST`，用掉 **LA 11-29 正常额度**；补发缺口仍 0。

## 观测

- runner 积压：dispatch 于 `00:09:30Z`，job 到 `00:46:47Z` 才起（约 37 分钟），整条 22 秒。上次同类积压是 2026-11-17 的 21 分钟；11-19..29 均在 20 秒内起 job。
- 列表滞后：公开作者 API 发布前后都返回 89 篇，**既不含** `5147628` 也**不含**前一天的 `5141742`，而同刻 per-article 端点与公开页均已 200；可见 `/yunwei37` profile 已渲染 90 篇且新文排第一。仍沿用"per-article 端点与公开页才是发布证据"。
- X `2122736534206181608`（Lean 证明检查成本）1,925 浏览 / 18 赞 / 4 转帖 / 8 书签 / 2 回复（上一快照 1,917/18/4/8/2），两条回复仍是意见，无需回复；`2122011756633665955`（bpf-gpu-server）1,035 浏览 / 30 赞 / 9 书签 / 1 回复（1,029/30/9/1）。
- 站点原文：`/tutorials/19-lsm-connect/` 的 `16843009".`、`/tutorials/17-biopattern/` 重复的 `compatibility issues`（2 次）、`/tutorials/15-javagc/` 的 `problem.In Linux` 与 `respectively.Finally` 粘连均未修，与源文一致。
- HN 无新回声：`search_by_date` 里带 `eunomia` 的最新故事仍是 50385391（AgentSight，2026-11-05，2 分 0 评论）。已登录的 X 搜索页 `https://x.com/search?q=eunomia.dev` 落登录引导页，回声检索只靠公开 HN 索引。
- 浏览器：CDP 9222 直连正常；本机 harness 用 `domcontentloaded` 加 settle 等待即可稳定读到 `.crayons-article__body`。

## 台账同步

`platforms/devto.json` 新增 `devto-4eom` 行与 `confirmed_source_urls` 映射（id 用 slug 尾段），`last_checked` 提到 2026-11-30，`browser_observations` 追加一条，`pending_verification` 的自 canonical 计数改为二十八并纳入 `devto-4eom`；`sources.json` 同步日期；`published.md`（LF）加行、刷新日期；`not-published.md`（CRLF）加 11-30 段并刷新日期。`check_media_ledger.py` 退出 0。

## 遗留

- canonical 仍为 DEV 自身（连续第二十八次）。根因仍在上游 `media-publisher`：`publish-multi` 从 `title/content/tags/is_draft/platforms` 重建 payload，`canonical_url` 到不了 DEV 分支；修复点是那两个 endpoint 文件的一个字段。
- 站点原文缺陷同前：19/17/15/24 未修。`docs/tutorials/**` 由上游同步，本地无该仓库，按 0/1/3/4/8/11/13/14/15/17/19/20/22 的先例只修准备稿。
- 英文 tutorial 在 DEV 上仍未映射的剩 `40-mysql`、`49-hid`、`bpftrace-tutorial`（`18-further-reading` 是目录页）。

## 下一次具体动作

1. 恢复知乎登录后，从 `53-egress-pacer` 起继续处理 23 条知乎任务（掘金恢复登录后可作备用发布通道）。
2. 若 DEV 继续日更：下一候选 `40-mysql`（`devto.json` 无该行；发布前同样用精确标题复查账号，并核对上游英文源文的围栏/标点缺陷、对照中文 `README.zh.md`）。
3. 下次巡检开工先探 CDP 9222；dispatch 后按 40 分钟量级预留 runner 排队时间，不要按"20 秒起 job"假设。