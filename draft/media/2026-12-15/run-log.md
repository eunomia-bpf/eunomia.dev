# 2026-12-15 内容巡检

- 模式：手动巡检（用户调用 `eunomia-content-patrol` 逐条执行），`2026-12-15T00:00–00:50Z`（+08 12-15 08:00–08:50）= LA `2026-12-14 16:00–16:50 PST`。
- 子技能：`eunomia-social-radar`（本日 checkpoint 已写入 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-15`，此处不复制）。本轮没有发布，因此不调用任何 publisher 子技能。

## 发布

- 本轮无发布，可执行任务为 0。逐条依据：
  - 知乎 23 条 `排队` 行仍在，但 `/creator` 落 `/signin?next=%2Fcreator`、cookie 无 `z_c0`，平台级 `阻塞` 不变。
  - 掘金 `/creator/home` 落回 `https://juejin.cn/`；DEV `/dashboard` 落 `/magic_links/new`（本地无 `DEV_TO_API_KEY`）；LinkedIn `/feed` 落 `/login/?session_redirect=…`；X 渲染访客视图且无 `auth_token`/`ct0`。巡检不做登录。
  - HN / Lobsters / 小红书：无 `排队` 行，状态为 `暂停` 或无账号，覆盖 0。
  - 唯一免登录通道（Medium/DEV 只补 ledger 确认缺失的英文长文，见 `draft/plan/README.zh.md`）已无候选：`docs/blog/posts/agent-work-unit.md` 是 `tags: daily-analysis`/`research` 的 daily-report 研究工作流文章，巡检从不发布；`docs/blog/posts/agentpprof-semantic-flamegraph.md` 属 AgentPProf，状态 `暂停`，`暂停` 不授权发布。
- 定时口径：`publish-posts` 的触发器是 `cron: '00 7 * * 2'`，2026-12-15 恰为周二，但 `.github/publisher/posts_queue.txt` 实测 0 字节，该定时 run 是空转。本轮未 dispatch，也未写队列行。
- 额度口径：开窗 `2026-12-15T00:00Z` = LA `2026-12-14 16:00 PST`。LA 12-14 正常额度**未使用**（无合格任务，不是漏发）：既不开新补发缺口，也不消耗额度。LA 12-01 补发缺口仍为 1 且同样无法核销（同一平台同日不重复发布，其余平台全部不可执行）。

## 真实异常与处置

- **Medium 的 Cloudflare 验证墙本轮对 story 页放行**，这是 12-13/12-14 连续两轮的未闭合项：`0f0a7e11dd73`、`5001bb9afab6`、`59aff1cc69a5`、`d8c070b5bd42` 四篇 story 文档都渲染出正文（无 `Just a moment...`、无 Turnstile），`medium.com/feed/@yunwei356` 始终 200 无挑战（10 条条目，最新仍是 SchedCP，`Mon, 14 Dec 2026 00:09:04 GMT`）。`/me/stories` 仍命中挑战，所以编辑器侧工作仍卡在用户登录，不是卡在验证墙。
- **一次自我误判已纠正（本轮代价最大的一处）**：工具回显会把 URL 里的 `/` 显示成 `-`。按字节解析 eBPF Foundation 那篇帖子的 HTML，其 6 条 eunomia.dev 带日期链接全是斜杠分段形式且逐个 200；而同一批链接经回显读成连字符形式，据此一度写出「外部站点链接 404、建议联系对方更正」。同理，把连字符字面量写进探测参数得到的结果与斜杠字面量逐字节相同——即回显不可用于判定 404。处置：所有路由断言改为在代码里用字符码拼接路径并打印 hex（`chr(47)` 连接），并另做 sitemap 字节普查：986 条 `<loc>` 中 456 条带日期 `/blog/` 位置全部斜杠分隔、0 条连字符。结论是外部链接无缺陷、无需对外联系。
- **`59aff1cc69a5` 的「改版前正文」缺陷复核后仍未闭合**（本轮一度误记为已闭合）。实测：文章内 10 个正文 H2（含 `What is Gthulhu?`）+ 11 H3 + 7 `pre` + 3 `figcaption`、canonical 指向 eunomia.dev 帖；当前源文 `docs/blog/posts/gthulhu-vllm-cpu-pressure.md` 是 9 个 `##` + 11 个 `###`，`## What is Gthulhu?` 在 `0481cdb4d13`（2026-11-01「restructure Gthulhu vLLM post as technical analysis」）被删。也就是说这组计数恰是 2026-10-31 发布 QA 记的改版前基线——漂移自 2026-11-02 起持续存在，需要登录后的编辑器改写才能消除。
- **DEV `55ne` 出现一次指标读数异常，记为访客 DOM 噪声**：某一遍渲染在打开的文章内出现 tile 式计数（`5 Likes. Like`、`1 Reply. Reply`、`0 reposts`、`1305 views`）；强制重载后这些标签不再出现，页面仍是 `Top comments (0)` 且 0 个 thread 节点，官方端点 5244715 报 `positive_reactions_count 0` / `comments_count 0`，`/api/articles/5244715/comments` 返回 404，同窗口两个兄弟条目（5182707、5176707）均 0/0。因此 `55ne` 仍记 0 反应 / 0 评论，不声称任何互动。
- **`HN 45963914` 不是帖子**：官方 Firebase item API 显示它是评论（`thomascountz`，2025-11-18）。本轮中途曾按旧 checkpoint 的措辞把它当 1 分帖监控，已核对后剔除，不再作为监控项。
- Bing 近期过滤的正确形态是 `qft=+filterui:age-lt10080`；`filters=ex1%3A%22ez5…%22` 形态会静默忽略日期参数、返回 2024 年 4 月的结果。命中链接也不能读渲染文本，需解码 `?u=a1…` 的 base64 目标——本轮 10 条解码后全是我方站点或同名账号，第三方 0 条。
- 浏览器栈第 9 次连续检查无需修复：`Chrome/146.0.7680.31` 在 `127.0.0.1:9222`，supervisor 日志尾部自 `2026-12-14 08:00:53 … Chromium ready on 127.0.0.1:9222, pid=43111` 未变，`/usr/local/bin/runuser` symlink 缺陷未复现。本轮标签 `patrol` 在 QA 后释放。
- 工具层：`web_search` 部分恢复——`"eunomia.dev" schedcp agentic Linux scheduler` 返回 10 条结果（startpage），另一条查询仍失败于 `Shared browser daemon unavailable`（ecosia/google/mojeek）。发现仍走可见 Bing 页面。
- 本轮收尾时 omp 的浏览器 broker 在释放 `patrol` 标签之后无法再开新标签，报 `Shared browser daemon unavailable`（`hub ps` 里 `omp.browser.headless` 为 `failed exit=21`），重试一次仍失败。可见 Chromium 栈本身健康：`http://127.0.0.1:9222/json/version` 仍返回 `Chrome/146.0.7680.31`。属 harness 侧 broker 问题而非浏览器栈缺陷，不影响本轮任何已完成的检查（radar 与 QA 都在标签释放前做完），留给下一轮开工时确认。

## Medium 缺陷复核（本轮唯一实质进展）

- 关闭（DOM 实测，无编辑器写入）：
  - `d8c070b5bd42` 的「无可见标题」——2026-11-03 记为 `h1: 0`、正文从 Mermaid 块开始；今天 `<title>`、`document.title`、`h1` 三处都是精确标题。
  - `d8c070b5bd42` 的论文链接 403——Medium 存下的 href 现为 `https://eunomia.dev/_content-assets/docs/papers/bpf-gpu-server.pdf`，实测 200、`application/pdf`、403,337 字节，并与站点自己帖子用的 href 逐字节相同（`/docs/papers/bpf-gpu-server.pdf` 才是 404；本轮中途一度把这两条路径记反，已按字节纠正）。
  - 两篇表格帖的裸竖线散文本——`59aff1cc69a5` 源文有 44 行表格，但今天两篇都渲染 0 个 `<table>`、正文 0 个 `|`，数字以标注散文形式保留（例：`Native epoll: 11.3 µs user time, 26.2 µs system time, 37.56 µs total.`）。
  - `0f0a7e11dd73` 首次可读并渲染精确标题；`5001bb9afab6` 仍渲染其标题（该缺陷 2026-12-11 已闭合）。
- 未闭合：`59aff1cc69a5` 的改版前正文漂移（见上）；`d8c070b5bd42` 的 `flowchart LR` 与 `5001bb9afab6` 的 `flowchart TD` 仍是单个 `pre` 内的裸 Mermaid——Medium 不渲染 Mermaid，故降为观感项。
- 唯一剩余的真实缺口是一个字段：`0f0a7e11dd73` 与 `7c5f45691ebd` 的 `canonical_url`（`publish.py` 不发送该字段，因此每条 API 发布都自指 canonical；`medium.json` 的 11 条 `published` 明细里 9 条 `canonical_url` 为空）。
- 归因：以上四条变化期间都没有编辑器写入 [INFERENCE] 属 Medium 侧渲染变化；本轮没有任何证据表明是我方修复。

## 站点侧发现（不属巡检写权限）

- `/tutorials/xpu/flamegraph/` 两条 NVIDIA 参考链接仍是死链并仍渲染在规范页上：`docs.nvidia.com/cupti/Cupti/index.html` 与 `…/Cupti/r_main.html#r_activity_api` 都渲染 `Page Not Found`，第三条 `…/api/structCUpti__ActivityKernel8.html` 与 `/cupti/index.html`、`…/api/group__CUPTI__ACTIVITY__API.html` 是 200。承 12-12/12-13/12-14，属源文修复范围。
- 四个已知英文教程缺陷在实页上逐字未变：`19-lsm-connect` 的 `16843009".`、`17-biopattern` 重复的 `compatibility issues with eBPF programs on different version`、`15-javagc` 的 `problem.In Linux` / `respectively.Finally`、`24-hide` 的 `Full source code: https:`。
- 规范页均为 200 且自指 canonical：`/tutorials/bpftrace-tutorial/`（13 H1 / 12 `pre`）、`/blog/2026/11/06/ai-lean-proof-checking-cost/`（1/7）、`/blog/2026/07/10/schedcp-agentic-linux-scheduler/`（1/6）、`/blog/2026/10/17/gthulhu-vllm-cpu-pressure/`（1/9）、`/blog/2026/09/24/qwen3-ebpf-in-kernel-inference/`（1/5）。附带事实：`schedcp-agentic-os` 这个 slug 没有任何带日期路由，sitemap 只有 `…/schedcp-agentic-linux-scheduler/` 与其 `/zh/` 对应页，虽然源文件名仍是 `docs/blog/posts/schedcp-agentic-os.md`。

## Ledger

- `platforms/medium.json`：`last_checked` 2026-12-14 -> 2026-12-15；`browser_observations` 新增 12-15 条目（验证墙放行、三项关闭、一项未关闭、裸 Mermaid、`/me/stories` 仍受挑战）；`pending_verification` 第 3 条改写为「编辑器侧只剩 `canonical_url` 一个字段」的口径；`published` 中 `medium-d8c070b5bd42` 与 `medium-59aff1cc69a5` 的 `notes` 各追加 12-15 复核结论。
- `platforms/devto.json`：`last_checked` 2026-12-12 -> 2026-12-15；`browser_observations` 新增 `55ne` 的 12-15 条目（端点 0/0、评论端点 404、`5 Likes` 读数记为访客 DOM 噪声、`552l` 与个人页 95 posts 不变）。
- `platforms/hackernews.json`：`last_checked` 2026-11-07 -> 2026-12-15；`browser_observations` 新增 12-15 条目（Firebase item API 取分、Algolia 日期过滤 0 条第三方 echo、`45963914` 是评论的更正）。
- 汇总日期：`sources.json` 的 `last_checked`、`published.md` 的 `Last checked`（LF 保持）、`not-published.md` 的 `Last checked`（CRLF 保持）、`.github/publisher/media/README.md:3` 一并推进到 2026-12-15。中途 checker 曾以 `ERROR: snapshot last_checked 2026-12-14 lags the newest platform last_checked 2026-12-15` exit 2 拦下——这正是该门的设计用途，随后在同一提交内补齐汇总日期。
- 覆盖度本轮不变：Medium 70/128（78 条 confirmed entries；较 12-13 run-log 记的 69 的 +1 来自 12-14 那次发布）、DEV 88/128、知乎 68/112、掘金 78/112、X 5/128、LinkedIn 11/128。`python3 .github/publisher/media/check_media_ledger.py` exit 0。
- `draft/plan/publishing-queue.zh.md`：新增 `### 2026-12-15 排期（LA 时区）`、更新时间 -> 2026-12-15。23 条知乎任务保持 `阻塞`，未改动任何队列行的状态。
- `.github/publisher/media/community-feedback.md`：`## Monitoring Log` 顶部新增 `### 2026-12-15` checkpoint（radar 范围与计时、无发布的逐条依据、验证墙放行与缺陷闭合、路由形态教训、DEV 读数异常、HN/X/Bing 读数、浏览器栈、ledger 门、下一个 checkpoint），未复制进本文件。

## 下一步

1. Medium 编辑器侧只剩 `canonical_url`：`0f0a7e11dd73` 与 `7c5f45691ebd` 两条，需用户在该可见 profile 登录 Medium（或改 `publish.py` 的载荷，终止后续每一发自指 canonical）。`59aff1cc69a5` 的改版前正文漂移同样需登录后的编辑器改写才有意义；两处裸 Mermaid 属观感项。
2. 知乎登录恢复后从首条 `排队` 任务继续（`docs/blog/posts/agentcgroup-characterization.zh.md`，沿用 `draft/media/2026-09-02/agentcgroup-characterization/zhihu.md`）。
3. 下一次 DEV 发布将是第 33 次自指 canonical；下一次 Medium 发布同理。修 `canonical_url` 载荷才能终止该序列。
4. 关注 SchedCP（2026-12-14）与 lean-proofs（2026-12-13）两篇的首个第三方 echo；本轮 Algolia 日期过滤与 Bing 近一周均为 0 条第三方。
5. 定时 `publish-posts` 每周二 07:00 运行；`posts_queue.txt` 已空、无候选，空转无影响。
6. 复核方法上的两条留存教训：URL 断言必须走字节（回显会把 `/` 变 `-`），平台计数异常必须回到官方端点复核（DEV 的 `5 Likes` 即是一例）。
