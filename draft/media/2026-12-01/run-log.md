# 2026-12-01 内容巡检运行日志

运行日按 +08 计（UTC `2026-12-01T00:00Z` 起，LA 2026-11-30 16:00 PST）。本次巡检完成**一条 DEV 发布**；队列里 23 条知乎任务仍是平台级 `阻塞`。补发缺口 0。

## 运行前状态

- CDP 9222 直接可用（`Chrome/146.0.7680.31`），supervisor 无需重启。
- 本地 `main` 落后 `origin/main` 5 个提交（agentsight 文档同步、agent-skills bump、联系邮箱、daily data brief、weekly org report、ebpf-qa 文档），rebase 后再动手。
- 仓库根目录的 `core.*` 与 `profile.html` 仍未跟踪，未纳入提交。
- `check_media_ledger.py` 改动前退出 0（DEV 84/128，116 条 confirmed），改动后退出 0（DEV 85/128，118 条 confirmed）。

## 任务选择

- 队列顶部 23 条 `排队` 任务全部是知乎；可见 Chrome `https://www.zhihu.com/creator` 仍落 `/signin?next=%2Fcreator`，平台级 `阻塞`，未消耗额度。
- 掘金 `/creator/home` 落回 `https://juejin.cn/`（未登录）；Medium `/me/stories` 显示 `Sign up`/`Sign in` 且 `No stories in draft.`，`MEDIUM_API_KEY` 仍不存在（一次瞬态 `Service Unavailable` 标题后恢复）；LinkedIn `/in/yunwei37` 落 `/authwall`；DEV web 会话也掉登录（`/dashboard` 落 `/magic_links/new`），secret-backed workflow 仍是唯一 DEV 通道。X `@yunwei37` 已登录（1,793 -> 1,799 posts）。
- 按"历史回补默认只处理 tutorial"取教程序列中最早的 DEV 缺口 `40-mysql`（`devto.json` 明细行与 `confirmed_source_urls` 都没有它）。发布前用 DEV 公开 API 复查账号 89 篇、精确标题与 `mysql` 词组命中 0；站点 `/tutorials/40-mysql/` 与 `/zh/tutorials/40-mysql/` 均 200（英文页 1 H1、5 H2、4 H3、3 `pre`、0 表格）。

## 准备稿

`draft/media/2026-12-01/40-mysql/devto.md` 是英文源文 `docs/tutorials/40-mysql/README.md` 的**逐字节副本**（6,872 字节，sha256 `9073dc1f572d5281f17f6e2a91b68dbc8ec2d5043b8629edbbe89eca8215740f` 相同），本篇**无需任何修改**：

- 0 图片、0 表格、0 相对链接（无需改写死链）。
- 3 个围栏全部带语言标签（1 `bt`、1 `bash`、1 `console`），无行内围栏粘连、无重复段落、无缺分号。
- 上游 `bpf-developer-tutorial` 的 `src/40-mysql/README.md` 与本地英文源 `diff` 为空。

## 发布事实

- 路径：`.github/publisher/posts_queue.txt`（1 条，字段 `path`/`tags`）-> commit `991eebc78db` 推送 `main` -> `gh workflow run publish-posts.yml -f platforms=devto -f publish_count=1 -f draft_only=false`。run 46542903603 在 `2026-12-01T00:13:23Z` 公开：<https://dev.to/yunwei37/using-ebpf-to-trace-mysql-queries-234k>，article id 5155150，tag `ebpf`/`linux`/`tutorial`/`kernel`，reading_time 4，0 反应 0 评论。workflow 随后自行推送 `4600fd9bf85` 清空队列。
- 正文对账：公开 `body_markdown` 与准备稿去首个 H1 后**逐字相同**（仅差 DEV 截掉的结尾换行，6,834 / 6,835 字符）。
- 结构对账（可见页 DOM）：1 个精确标题 h1、5 个正文 H2（`Background: MySQL and eBPF`、`Tracing MySQL Queries with eBPF`、`Running the Script`、`What Can We Learn from Tracing MySQL?`、`Conclusion`）、4 个 H3（`MySQL`、`eBPF`、`Explanation of the Script`、`Sample Output`）、0 个 H4、3 个 `pre`（DEV 把 `bt` 重标为 `plaintext`、`bash` 映射为 `shell`、`console` 保留）、0 正文图片、0 表格、0 泄漏围栏、4 个 tag 芯片、`Top comments (0)`、外链（`src/40-mysql`、`bpftime`、`bpf-developer-tutorial`、`eunomia.dev/tutorials/`）全部可达、结尾完整。
- 额度：发布时刻 `2026-12-01T00:13:23Z` = LA `2026-11-30 16:13 PST`，用掉 **LA 11-30 正常额度**（LA 11-30 当日此前无其它发布）；补发缺口仍 0。

## 观测

- runner 积压：dispatch 于 `00:10:02Z`，job `00:13:10Z` 起（约 3 分钟排队），整条 20 秒。对比 11-30 的 37 分钟积压，排队时间波动大，仍不能按"20 秒起 job"假设。
- 列表滞后**未复现**：公开作者 API 在发布后立即返回 92 篇，**包含** `5155150`、前一天的 `5147628` 与 `5141742`；可见 `/yunwei37` profile 也渲染 92 篇且新文排第一。此前 11-23..11-30 连续复现的分钟级滞后今天消失；仍沿用"per-article 端点与公开页才是发布证据"。
- X `2122736534206181608`（Lean 证明检查成本）1,935 浏览 / 18 赞 / 4 转帖 / 8 书签 / 2 回复（上一快照 1,925/18/4/8/2），两条回复仍是意见，无需回复；`2122011756633665955`（bpf-gpu-server）1,040 浏览 / 30 赞 / 9 书签 / 1 回复（1,035/30/9/1），唯一回复仍是 `@sunilmehta_si` 的转述。
- 站点原文：`/tutorials/19-lsm-connect/` 的 `16843009".`、`/tutorials/17-biopattern/` 重复的 `compatibility issues`（2 次）、`/tutorials/15-javagc/` 的 `problem.In Linux` 与 `respectively.Finally`、`/tutorials/24-hide/` 的 `Full source code: https:` 分裂链接与重复结尾句均未修，与源文一致。
- HN 无新回声：`search_by_date` 里带 `eunomia` 的最新故事仍是 50385391（AgentSight，2026-11-05，2 分 0 评论）。
- DEV 渲染细节：`bt` 围栏被重标为 `plaintext`、`bash` 映射为 `shell`（均为 DEV 的机械改写，非内容缺陷）。
- 浏览器：CDP 9222 直连正常；`domcontentloaded` 加 settle 等待即可稳定读到 `.crayons-article__body`。

## 台账同步

`platforms/devto.json` 新增 `devto-234k` 行与 `confirmed_source_urls` 映射（id 用 slug 尾段），`last_checked` 提到 2026-12-01，`browser_observations` 追加一条，`pending_verification` 的自 canonical 计数改为二十九并纳入 `devto-234k`；`sources.json` 同步日期；`published.md`（LF）加行、补 11-30/12-01 列表观测、刷新日期；`not-published.md`（CRLF）加 12-01 段并刷新日期；`draft/plan/publishing-queue.zh.md` 加 12-01 排期段、已核定行并改下一候选为 `49-hid`；`community-feedback.md` 加 12-01 巡检记录。`check_media_ledger.py` 退出 0（DEV 85/128，118 条 confirmed）。

## 遗留

- canonical 仍为 DEV 自身（连续第二十九次）。根因仍在上游 `media-publisher`：`publish-multi` 从 `title/content/tags/is_draft/platforms` 重建 payload，`canonical_url` 到不了 DEV 分支；修复点是那两个 endpoint 文件的一个字段。
- 站点原文缺陷同前：19/17/15/24 未修。`docs/tutorials/**` 由上游同步，本地无该仓库，按 0/1/3/4/8/11/13/14/15/17/19/20/22 的先例只修准备稿（本篇无需修）。
- 英文 tutorial 在 DEV 上仍未映射的剩 `49-hid`、`bpftrace-tutorial`（`18-further-reading` 是目录页）。

## 下一次具体动作

1. 恢复知乎登录后，从 `53-egress-pacer` 起继续处理 23 条知乎任务（掘金恢复登录后可作备用发布通道）。
2. 若 DEV 继续日更：下一候选 `49-hid`（`devto.json` 无该行；发布前同样用精确标题复查账号，并核对上游英文源文的围栏/标点缺陷、对照中文 `README.zh.md`）。
3. 下次巡检开工先探 CDP 9222；runner 排队时间波动大（本次约 3 分钟，11-30 曾 37 分钟），仍按 40 分钟量级预留，不要按"20 秒起 job"假设。
