# 2026-11-29 内容巡检运行日志

运行日按 +08 计（UTC `2026-11-29T00:00Z` 起，LA 2026-11-28 16:00 PST）。本次巡检完成**一条 DEV 发布**；队列里 23 条知乎任务仍是平台级 `阻塞`。补发缺口 0。

## 运行前状态

- CDP 9222 直接可用（`Chrome/146.0.7680.31`），无需再打 `runuser` 软链。
- 本地 `main` 落后 `origin/main` 2 个提交（`5cc5520626d` 日报、`06a7eff0541` ebpf-qa），rebase 后再动手。
- 仓库根目录的 `core.*` 与 `profile.html` 仍未跟踪，未纳入提交。
- `check_media_ledger.py` 改动前退出 0（DEV 82/128，112 条 confirmed），改动后退出 0（DEV 83/128，114 条 confirmed）。

## 任务选择

- 队列顶部 23 条 `排队` 任务全部是知乎；可见 Chrome `https://www.zhihu.com/creator` 仍落 `/signin?next=%2Fcreator`，平台级 `阻塞`，未消耗额度。
- 掘金 `/creator/home` 落回 `https://juejin.cn/` 且导航为 登录/注册；Medium `/me/stories` 仍 `Sign up`/`Sign in` 且 `No stories in draft.`，`MEDIUM_API_KEY` 仍不存在；LinkedIn `/in/yunwei37` 落 `/authwall`（`Sign Up | LinkedIn`）；DEV web 会话也掉登录，secret-backed workflow 仍是唯一 DEV 通道。X `@yunwei37` 已登录（1,778 -> 1,788 posts）。
- 按"历史回补默认只处理 tutorial"取教程序列中最早的 DEV 缺口 `29-sockops`（`devto.json` 明细行与 `confirmed_source_urls` 都没有它）。发布前用 DEV 公开 API 复查账号 89 篇、标题含 `sockops` 0 篇；站点 `/tutorials/29-sockops/` 与 `/zh/tutorials/29-sockops/` 均 200。

## 准备稿

`draft/media/2026-11-29/29-sockops/devto.md` 只在源文 `README.md:21` 改一处：相对图片 `![merbridge](merbridge.png)` -> `https://eunomia.dev/_content-assets/docs/tutorials/29-sockops/merbridge.png`（200，`image/png`，与线上页 `src` 同一资源）。其余 15,072 字节不变（合计 15,134 字节）：

- 1 个 H1、3 个正文 H2、5 个 H3、0 个 H4、13 个围栏全部带语言标签（3 `c`、5 `shell`、3 `console`、2 `sh`）、1 图片、0 表格、0 相对链接。
- 无行内围栏粘连、无缺分号、无重复段落，与 4/8/11/13/14/15/17/19/22/24 的源文缺陷不同；13 段代码与中文 `README.zh.md` 逐块一致，仅缩进与翻译过的 shell 注释不同。
- 三处行尾空格（`:9`/`:76`/`:78`/`:164`）与一处围栏注释里的尾随空格按原样保留，不影响渲染。

## 发布事实

- 路径：`.github/publisher/posts_queue.txt`（1 条，字段 `path`/`tags`）-> commit `89cdf968bf6` 推送 `main` -> `gh workflow run publish-posts.yml -f platforms=devto -f publish_count=1 -f draft_only=false`。run 46205657557 在 `2026-11-29T00:17:40Z` 公开：<https://dev.to/yunwei37/ebpf-development-practices-accelerating-network-request-forwarding-with-sockops-3o09>，article id 5141742，tag `ebpf`/`linux`/`tutorial`/`kernel`，reading_time 9，0 反应 0 评论。workflow 随后自行推送 `029e5de43b5` 清空队列。
- 正文对账：公开 `body_markdown` 与准备稿去首个 H1 后**逐字相同**（15,045 字符）。
- 结构对账（可见页 DOM）：1 个精确标题 h1、3 个正文 H2（`Leveraging eBPF Sockops for Performance Optimization`、`Example Program`、`References`）、5 个 H3、0 个 H4、13 个 `pre`（3 `c` + 7 `shell` + 3 `console`；源文 `sh` 被 DEV 渲染为 `shell` 且保留标签）、1 张正文图片（`_content-assets` 经 DEV 代理，`naturalWidth` 800）、0 表格、0 泄漏围栏、4 个 tag 芯片、`Top comments (0)`、结尾完整（`The original link of this article: https://eunomia.dev/tutorials/29-sockops`）。
- 额度：发布时刻 `2026-11-29T00:17:40Z` = LA `2026-11-28 16:17 PST`，用掉 **LA 11-28 正常额度**；补发缺口仍 0。

## 观测

- 运行延迟：dispatch 后约 5 秒起 job，整条 25 秒。
- 列表滞后：公开作者 API 发布前 89 篇（无 `sockops` 标题），发布后仍 89 篇且**不含** `5141742`，而同刻 per-article 端点与可见公开页均已 200；同日列表已补进前一天的 `5135832`，仍沿用"per-article 端点与公开页才是发布证据"。
- X `2122736534206181608`（Lean 证明检查成本）1,917 浏览 / 18 赞 / 4 转帖 / 8 书签 / 2 回复（上一快照 1,897/18/4/8/2）；`2122011756633665955`（bpf-gpu-server）1,029 浏览 / 30 赞 / 9 书签 / 1 回复（1,022/30/9/1），唯一回复仍是 `@sunilmehta_si` 11-16 的复述。
- 站点原文：`/tutorials/29-sockops/` 1 个 H1、3 个 H2、5 个 H3、13 个代码块、0 表格、图片 `merbridge.png` 已加载，与源文一致。三处已知缺陷仍未修：`/tutorials/19-lsm-connect/` 的 `16843009".`、`/tutorials/17-biopattern/` 重复的 `compatibility issues`（2 次）、`/tutorials/15-javagc/` 的 `problem.In Linux`（2 次）。
- HN 无新回声：`search_by_date` 里带 `eunomia` 的最新故事仍是 50385391（AgentSight，2026-11-05，2 分 0 评论）。
- 浏览器：本机 harness 不接受 `wait_until: "commit"`（报 `must be navigation wait condition`），改用 `domcontentloaded` 加 settle 等待；DEV 文章页在二次 attach 时 `.crayons-article__body` 曾短暂为 `null`，重开一次即稳定。

## 台账同步

`platforms/devto.json` 新增 `devto-3o09` 行与 `confirmed_source_urls` 映射（id 用 slug 尾段），`last_checked` 提到 2026-11-29，`browser_observations` 追加一条，`pending_verification` 的自 canonical 计数改为二十七并纳入 `devto-3o09`；`sources.json` 同步日期；`published.md`（LF）加行、刷新日期并补 11-29 的列表观察；`not-published.md`（CRLF）加 11-29 段。`check_media_ledger.py` 退出 0。

## 遗留

- canonical 仍为 DEV 自身（连续第二十七次）。根因仍在上游 `media-publisher`：`publish-multi` 从 `title/content/tags/is_draft/platforms` 重建 payload，`canonical_url` 到不了 DEV 分支。
- 站点原文缺陷同前：19/17/15 未修，24-hide 的两处也未修。`docs/tutorials/**` 由上游同步，本地无该仓库，按 0/1/3/4/8/11/13/14/15/17/19/20/22 的先例只修准备稿。
- 英文 tutorial 在 DEV 上仍未映射的剩 `37-uprobe-rust`、`40-mysql`、`49-hid`、`bpftrace-tutorial`，以及 `confirmed_source_urls` 之外但有公开副本的 `0-introduce`、`3-fentry-unlink`、`cgroup`、`features/bpf_token`（`18-further-reading` 是目录页，`38-btf-uprobe/test-verify` 是子目录附录）。

## 下一次具体动作

1. 恢复知乎登录后，从 `53-egress-pacer` 起继续处理 23 条知乎任务（掘金恢复登录后可作备用发布通道）。
2. 若 DEV 继续日更：下一候选 `37-uprobe-rust`（`devto.json` 无该行；发布前同样用精确标题复查账号，并核对上游英文源文的围栏/标点缺陷、对照中文 `README.zh.md`）。
3. 下次巡检开工先探 CDP 9222；本机 harness 用 `domcontentloaded` 加 settle，不要传 `wait_until: "commit"`。