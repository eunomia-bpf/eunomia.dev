# 2026-12-03 内容巡检运行日志

运行日按 +08 计（UTC `2026-12-03T00:00Z` 起，LA 2026-12-02 16:00 PST）。本次巡检完成**一条 DEV 发布**；队列里 23 条知乎任务仍是平台级 `阻塞`。上一运行日（12-02）巡检没有运行，补发缺口从 0 变 1（LA 12-01），今日不可核销。

## 运行前状态

- CDP 9222 起始失效（exit 7）：supervisor 日志只有 "waiting for config"，根因是已知的镜像缺陷——PID 1 的 pre-services hook `PATH` 缺 `/usr/sbin`（没有 `runuser`）。`sudo -n ln -sfn /usr/sbin/runuser /usr/local/bin/runuser` 后 supervisor 恢复：`Chromium ready on 127.0.0.1:9222, pid=41358`（`Chrome/146.0.7680.31`）。与 11-14/11-19/11-20/11-26 是同一缺陷、同一修法。
- `omp.browser.headless` daemon 自身起不来（exit 21）：旧容器主机 `coder-46a1d84c...` 留下的 Chromium profile 锁（pid 1911365）。不与其缠斗，按 11-27 先例全部浏览器操作改 `app.cdp_url` 附着可见 Chrome。
- 本地 `main` 开工时在 `8117639c841`，队列 commit 推送前 rebase 掉一天一发的 daily data brief。
- 仓库根目录 14 个 `core.*` 与 `profile.html` 仍未跟踪，未纳入提交。
- `check_media_ledger.py` 改动前退出 0（DEV 85/128，118 条 confirmed）。
- 12-02 没有巡检：定时 `publish-posts` run 46805070574（`2026-12-02T03:46:48Z`）队列空、空转退出（"No posts in queue to publish"），因此 LA 12-01 额度作废且 `49-hid` 停了一天。

## 任务选择

- 队列里 23 条 `排队` 任务全部是知乎，平台级 `阻塞`（可见 Chrome `https://www.zhihu.com/creator` 落 `/signin?next=%2Fcreator`，承 12-01 检查，本次未逐平台重验）。
- 教程序列中最早的 DEV 缺口是 `49-hid`（`devto.json` 明细行与 `confirmed_source_urls` 都没有它）。发布前复查：`grep '49-hid' devto.json sources.json` = 0；站点 `/tutorials/49-hid/` 与 `/zh/tutorials/49-hid/` 均 200。掘金有 `49-hid` 的中文副本发布记录，与本任务无关。

## 准备稿

`draft/media/2026-12-03/49-hid/devto.md` 是英文源文 `docs/tutorials/49-hid/README.md` 的**逐字节副本**（17,067 字节，sha256 `a41dbb321f5d5d7028043322ea85e3a7d4761efe90d6b4edec50597da5413a5d` 相同），本篇**无需任何修改**：

- 0 图片、0 表格、0 相对链接（无需改写死链），15 个绝对外链。
- 14 个围栏：9 `c`、3 `bash` 全部带语言标签；源 325-334 行的报告格式块本就无标签（内容是逐字节说明，不是代码），上游副本相同，DEV 渲染时机械重标 `plaintext`，记录为平台行为而非源缺陷。
- 无行内围栏粘连、无重复段落、无 `".` 类标点缺陷。
- 上游 `bpf-developer-tutorial` 的 `src/49-hid/README.md` 与本地英文源 `diff` 为空。

## 发布事实

- 路径：`.github/publisher/posts_queue.txt`（1 条，字段 `path`/`tags`，`path` 按 40-mysql 先例用准备稿路径 `draft/media/2026-12-03/49-hid/devto.md`）-> commit 推送 `main` -> `gh workflow run publish-posts.yml -f platforms=devto -f publish_count=1 -f draft_only=false`。run 47128898243 在 `2026-12-03T14:38:24Z` 公开：<https://dev.to/yunwei37/ebpf-tutorial-fixing-broken-hid-devices-without-kernel-patches-2l9h>，article id 5176707，tag `ebpf`/`linux`/`tutorial`/`kernel`，0 反应 0 评论。workflow 随后自行推送 `6d20a2c3cb7` 清空队列。
- 正文对账：公开 `body_markdown`（17,017 字符）与准备稿去首个 H1 后**逐字相同**，唯 DEV 给那个无标签围栏机械加了 `plaintext` 标签；按"只给行首开栏的无标签围栏加标签"做一次机械替换后与公开正文完全一致。
- 结构对账（可见页 DOM，`app.cdp_url` 附着）：1 个精确标题 h1、11 个正文 H2（`The HID Device Problem`、`Enter HID-BPF`、`Why Virtual Devices for Learning?`、`Implementation: The Virtual HID Device`、`The BPF Program: Intercepting HID Events`、`Putting It All Together`、`Understanding HID Report Format`、`Compilation and Execution`、`Experimenting with Modifications`、`Summary`、`References`）、3 个 H3（`Creating the Virtual Mouse`、`Sending Synthetic Mouse Events`、`Understanding struct_ops`）、0 个 H4、14 个 `pre`（9 `c` + 3 `shell`（含 `bash`）+ 1 `plaintext`）、0 正文图片、0 表格、0 泄漏围栏、4 个 tag 芯片（`#ebpf` `#linux` `#tutorial` `#kernel`）、0 reactions、`Top comments (0)`、结尾完整（`Who-T Blog: udev-hid-bpf Quickstart`）。
- 额度：发布时刻 `2026-12-03T14:38:24Z` = LA `2026-12-03 06:38 PST`，用掉 **LA 12-03 正常额度**（LA 12-03 当日此前无其它发布）。LA 12-01 补发缺口仍 1 条：当日仅 DEV 有资格而 DEV 已用常规额度，故不可用；LA 12-02 正常额度空过（无人有资格也没人提交），与 12-01 一并留待后续有资格平台核销。

## 观测

- runner 零积压：dispatch `14:37:59Z`，job `14:38:11Z` 起（约 12 秒），整条约 30 秒。11-30 曾 37 分钟、12-01 约 3 分钟，波动大，仍按 40 分钟量级预留。
- 列表滞后**未复现**：公开作者 API（`/api/articles?username=yunwei37&per_page=100`，注意旧记忆里的 `/api/articles/yunwei37` 是 404）发布后立即 93 篇且 `5176707` 排第一；可见 `/yunwei37` profile 也列出该文（60 story cards 首屏含新文）。仍沿用"per-article 端点与公开页才是发布证据"。
- X `2122736534206181608`（Lean 证明检查成本）1,953 浏览 / 18 赞 / 4 转帖 / 8 书签 / 2 回复（上一快照 1,935/18/4/8/2），两条回复仍是意见，无需回复；`2122011756633665955`（bpf-gpu-server）1,047 浏览 / 30 赞 / 9 书签 / 1 回复（1,040/30/9/1），唯一回复仍是 `@sunilmehta_si` 的转述。profile `1,816 posts`（12-01 为 1,799），新增是操作者本人的 12-02 Claude 观察帖与 11-29 bare-metal OS 帖，非巡检内容。
- HN 无新回声：`search_by_date` 里带 `eunomia` 的最新故事仍是 50385391（AgentSight，2026-11-05，2 分 0 评论）。
- 站点原文：`/tutorials/19-lsm-connect/` 的 `16843009".`、`/tutorials/17-biopattern/` 重复的 `compatibility issues`、`/tutorials/15-javagc/` 的 `problem.In Linux` 与 `respectively.Finally`、`/tutorials/24-hide/` 的 `https:` 分裂链接与重复结尾句均未修（承 12-01，未单独复查）。
- DEV 渲染细节：`bash` 映射为 `shell`、无标签围栏重标 `plaintext`（均为 DEV 的机械改写，非内容缺陷）。canonical 仍为 DEV 自身（连续第三十次）。
- 浏览器：`tab.waitFor(数字)` 在附着模式下不可用（报 selector 必须字符串），用 `await new Promise(r => setTimeout(r, ms))` 代替；X 的 `-/:99` 等计数用 `article` 的 `aria-label` 与 innerText 正则读取（graphql 匿名请求 403，未用它）。

## 台账同步

`platforms/devto.json` 新增 `devto-2l9h` 行与 `confirmed_source_urls` 映射（id 用 slug 尾段），`last_checked` 提到 2026-12-03，`browser_observations` 追加一条，`pending_verification` 的自 canonical 计数改为三十并纳入 `devto-2l9h`；`sources.json` 同步日期；`published.md`（LF）加行、列表观测补 12-01 的 92 篇与 12-03 的 93 篇、刷新日期；`not-published.md`（CRLF）加 12-03 段并刷新日期；`draft/plan/publishing-queue.zh.md` 加 12-03 排期段、已核定行、剩余队列下一候选改为 `bpftrace-tutorial`；`community-feedback.md` 加 12-03 巡检记录（含本条 run 之外的浏览器修复与 12-02 空转）。`check_media_ledger.py` 退出 0（DEV 86/128）。

## 遗留

- canonical 仍为 DEV 自身（连续第三十次）。根因仍在上游 `media-publisher`：`publish-multi` 从 `title/content/tags/is_draft/platforms` 重建 payload，DEV 分支只送 `title/body_markdown/tags/published`，`canonical_url` 到不了；修复点是那两个 endpoint 文件的一个字段。
- 站点原文缺陷同前：19/17/15/24 未修。`docs/tutorials/**` 由上游同步，按先例只修准备稿（本篇无需修）。
- 英文 tutorial 在 DEV 上仍未映射的剩 `bpftrace-tutorial`（`18-further-reading` 是目录页）。
- `omp.browser.headless` 的旧 profile 锁未处理；下次巡检仍直接用 `app.cdp_url` 附着。
- 补发缺口 1 条（LA 12-01）待核销，需一个有资格的第二个平台。

## 下一次具体动作

1. 恢复知乎登录后，从队列顶部继续处理 23 条知乎任务；恢复后优先核销 LA 12-01 补发缺口。
2. 若 DEV 继续日更：下一候选 `bpftrace-tutorial`（`devto.json` 无该行；发布前同样用精确标题复查账号，并核对上游英文源文的围栏/标点缺陷、对照中文 `README.zh.md`）。
3. 下次巡检开工先探 CDP 9222（若死，先做 `runuser` 符号链接修复）；runner 排队时间波动大，仍按 40 分钟量级预留。
