# 2026-12-16 内容巡检

- 模式：手动巡检（用户调用 `eunomia-content-patrol` 逐条执行），`2026-12-16T00:04–00:55Z`（+08 16 08:04–08:55）= LA `2026-12-15 16:04–16:55 PST`。
- 子技能：`eunomia-social-radar`（本日 checkpoint 已写入 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-16`，此处不复制）。本轮没有发布，因此不调用任何 publisher 子技能。

## 发布

- 本轮无发布，可执行任务为 0。逐条依据：
  - 知乎 23 条 `排队` 行仍在，但 `/creator` 落 `https://www.zhihu.com/signin?next=%2Fcreator`（页面标题是知乎登录页），平台级 `阻塞` 不变。
  - 掘金 `/creator/home` 落回 `https://juejin.cn/`，3 个 cookie 中没有 `sessionid`/`sessionid_ss`/`sid_guard`；DEV `/dashboard` 落 `/magic_links/new`（本地也无 `DEV_TO_API_KEY`）；LinkedIn `/feed` 落 `/login/?session_redirect=https%3A%2F%2Fwww.linkedin.com%2Ffeed%2F` 且只有 `JSESSIONID`；X `/home` 渲染访客视图、无 `auth_token`/`ct0`。巡检不做登录。
  - HN / Lobsters / 小红书：无 `排队` 行，状态为 `暂停` 或无账号，覆盖 0。
  - 唯一免登录通道（Medium/DEV 只补 ledger 确认缺失的英文长文）本轮按程序复核后仍无候选：2026 年的未映射英文博文只有 `docs/blog/posts/agent-work-unit.md`（front matter `date: 2026-07-20`、`tags: daily-analysis`，属 daily-report 研究工作流，巡检从不发布）与 `docs/blog/posts/agentpprof-semantic-flamegraph.md`（2026-06-24，AgentPProf 状态 `暂停`，`暂停` 不授权发布）；DEV 的 5 篇未映射英文教程文件全是索引/子页（`docs/tutorials/18-further-reading/README.md`、`docs/tutorials/index.md`、`docs/tutorials/compatibility.md`、`docs/tutorials/38-btf-uprobe/test-verify/README.md`、`docs/tutorials/42-xdp-loadbalancer/connect.md`），不是可发布文章。
- 定时口径：`publish-posts` 的触发器是 `cron: '00 7 * * 2'`、`runs-on: ubuntu-24.04`。本轮事实更正：GitHub Actions 在 2026-12-15（周二）**没有任何 schedule 运行**（`gh api` 查该 workflow 的 schedule 事件，上一条是 `2026-12-08T19:11:47Z`），即 12-15 run-log 记的「该定时 run 是空转」不成立——不是空转，是这次定时没触发。`posts_queue.txt` 实测 0 字节，所以无损失；本轮未 dispatch，也未写队列行。
- 额度口径：开窗 `2026-12-16T00:04Z` = LA `2026-12-15 16:04 PST`。LA 12-15 正常额度**未使用**（无合格任务，不是漏发）：既不开新补发缺口，也不消耗额度。LA 12-01 补发缺口仍为 1 且仍无法核销（所有浏览器平台登出）。

## 真实异常与处置

- **Medium 编辑面的性质被更正（本轮最重要的一处）**：`/me/stories` 渲染的是登出壳（页面文本 `No stories in draft.`），不是 12-13/12-14 记的 Cloudflare `Just a moment…` 挑战；medium.com 首页也正常加载。处置：`medium.json` 的 `pending_verification` 第 3 条改写为「缺条件是操作员登录」，编辑器侧事项（`59aff1cc69a5` 改版前正文、两处裸 Mermaid、两条 `canonical_url`）都归到登录条件，不再挂在验证墙上。
- **Medium 账号内容对账缺口（新事实，记为缺口而非错误）**：把 `/@yunwei356` 翻到底可枚举 **30 个去重后的 story id**，而 `medium.json` 只有 11 条 `published` 行、覆盖统计 70/128；Medium 的 28 篇未映射英文教程里有 **23 篇已在 DEV 发布过**。账号页上存在、但台账既无行也无 `confirmed_source_urls` 映射的例子包括 `eBPF Tutorial by Example 32: Wall Clock Profiling with Combined On-CPU and Off-CPU Analysis`、`A Taxonomy of GPU Bugs: 19 Defect Classes for CUDA Verification`、`An Empirical Study: AI Agent Rules Need Context and Layered Enforcement`、`ActPlane: Pushing Agent Harness Enforcement Down to Kernel eBPF`。结论：台账覆盖是「已记录 URL」的下界，不是账号内容数；建议按账号列表整体重建 Medium 台账行，而不是逐条补。另注意基数差异——此前 profile 笔记记的 62 是链接元素数，本轮 30 是按 story id 去重，两者不是同一口径。
- **`0f0a7e11dd73` / `7c5f45691ebd` 的 canonical 风险关闭**：两篇的 `link[rel=canonical]` 都等于自身 Medium URL（DOM 实测），因此自指 canonical 从推断变成确认，也不需要 Medium Pro；剩下的只是台账 `canonical_url` 字段为空（该字段在 Medium 是 Pro 项，且 `publish.py` 不发送它）。
- **一处读数口径冲突，不自行挑基线**：X 个人主页关注数，12-15 排期写 1,970、12-15 checkpoint 写 1,973。本轮不判定哪个对，只记差异并把「以后差值只读台账/checkpoint」写进 checkpoint，避免用互相矛盾的基线算增量。
- **`web_search` 全线不可用**：startpage / duckduckgo 报 `no renderable content`，ecosia / google / mojeek 报 `Shared browser daemon unavailable`；`hub ps` 显示 `omp.browser.headless: failed exit=21`，即 12-15 收尾记下的 harness 浏览器 broker 故障**连续第 2 轮仍在**（重试无改善）。可见 Chromium 栈本身健康，因此只影响 `web_search`，发现工作改走可见 Bing 页面完成。
- **Bing 的日期过滤陷阱**：RSS 形态 `&format=rss&qft=+filterui:age-lt10080` 会静默忽略日期过滤（返回希腊女神 Wikipedia、`eunomia.eco`、theoi.com 等陈旧/同名结果）；带过滤的 HTML 形态（渲染页保留 `filterui:age-lt10080` 标记）解出的 10 个目标全是我方页面或同名账号，第三方 0 条。
- **一条无法核验的线索**：同一次渲染出现 `skillsmcp.com/creators/eunomia-bpf/eunomia.dev/agents-skills-eunomia-community-radar`。本站 `getent hosts skillsmcp.com` 无记录、浏览器 `net::ERR_NAME_NOT_RESOLVED`、`curl` 返回 000，因此按「本机不可核验」记录，不声称存在镜像。
- 浏览器栈第 10 次连续检查无需修复：`http://127.0.0.1:9222/json/version` 返回 `Chrome/146.0.7680.31`，`/var/log/gem/browser-supervisor.log` 尾部自 `2026-12-14 08:00:53 … Chromium ready on 127.0.0.1:9222, pid=43111` 未变，`/usr/local/bin/runuser` symlink 缺陷未复现。本轮标签 `radar` / `radar2` / `radar3` / `radar4` 在 QA 后全部关闭：`browser.close(all)` 只回收了 2 个托管标签，经 CDP attach 的 `radar4` 需另走 `/json/close/<targetId>` 才关掉（HTTP 200，随后 `/json` 只剩 `chrome://newtab/`）——即「释放托管标签」不等于「无残留标签」，收尾要复查 `/json`。

## Medium 复核（本轮实质进展）

- 登出态、五篇 story 文档零插页；RSS `medium.com/feed/@yunwei356` 200、10 条，最新仍是 `Can an AI Agent Tune the Linux Scheduler?…`（`Mon, 14 Dec 2026 00:09:04 GMT`，开窗时 48.3 h）。
- `0f0a7e11dd73`：精确标题；正文小标题是 **6 × H3**，逐条对应源文 6 个 `##`（文内唯一 H2 是订阅块）。12-15 的 RSS QA 把这些记成 `<h4>`，本轮 DOM 为 `<h3>`，以 DOM 为准。0 `pre`、0 表格、0 `|`；1 张 figure（699×532，alt `SchedCP control-plane design`）；外链 arXiv 2509.01245 ×2、`github.com/eunomia-bpf/schedcp` ×2、`docs.kernel.org/scheduler/sched-ext.html`、`modelcontextprotocol.io`。
- `7c5f45691ebd`：精确标题；7 × H3 对应源文 7 个 `##`；1 `pre`、0 表格；figure 699×440；外链 Cerebras 博客、SemiAnalysis、`github.com/yunwei37/proofserve` 与 `releases/tag/v0.1.0`、`https://eunomia.dev/_content-assets/docs/papers/proofserve.pdf`。
- `5001bb9afab6`：标题渲染；5 × H3 对应源文 5 个 `##`；0 正文图片；单个 `pre` 文本以 `flowchart TD ⏎ A["C: tokenize text, load BF16 weights"]` 开头——裸 Mermaid 仍未解决。
- `d8c070b5bd42`：精确标题（`<title>` 与 `h1`）；0 正文 H2 / 8 H3；1 `pre` 内含裸 `flowchart LR`；PDF href 为 `https://eunomia.dev/_content-assets/docs/papers/bpf-gpu-server.pdf`；canonical = 自身。即 12-15 记下的关闭项全部保持。
- `59aff1cc69a5`：仍是改版前结构——10 个正文 H2（含 `What is Gthulhu?`）+ 11 H3 + 7 `pre` + 3 `figcaption`，对源文 `docs/blog/posts/gthulhu-vllm-cpu-pressure.md` 的 9 `##` + 11 `###`；三张图都解码（1625×914 gif、两张 680×392 png，`broken: 0`），0 表格、0 `|`，canonical 正确指向 `…/blog/2026-10-17/gthulhu-vllm-cpu-pressure/`。漂移自 2026-11-02 起持续，只有登录后的编辑器重写能消除。
- 归因：本轮同样没有任何编辑器写入，以上状态变化（若有）属 Medium 侧 [INFERENCE]。

## DEV / HN / X / 站点抽查

- DEV `55ne`（id 5244715，92.4 h）：精确标题、11 个正文 H2 / 17 H3 / 5 H4、25 `pre`、0 表格、`Top comments (0)`、aria `Like = 0` / `Jump to Comments = 0`、canonical = 自身（连续第 32 次）。口径：`<article>` 内会混入广告位与评论区小标题（`Custom VMs From 1 to 96 vCPUs From $0.18/hr`、`Frontier performance, built on AMD`、`Top comments (0)`），统计正文标题必须排除，否则 11 会读成 13。`552l`（5182707，278.6 h）13 个唯一 H1 / 12 `pre`、自指 canonical；个人页 `/yunwei37` 为 `95 posts`。
- HN：Firebase item API 取分——`50755000` 13 分、`kids` 1、后代 2，`jimbobbam` 的 `Interesting. But why?`（50773458）仍由 `yunwei37` 以 `Better performance, observability, security and safety, and other things`（50781536）在线内答完，无待办；`50766386` 2 分 / 0 评论；`50385391` 自 2026-11-06 恒为 2 / 0。Algolia `search_by_date` 的日期过滤需 epoch：`numericFilters=created_at_i>1796630400`（= 2026-12-07T08:00:00Z）；本轮第一次探测误用 2025 年的 epoch 而返回陈旧命中，改正后 `ebpfos`/`eunomia.dev`/`ebpfos-linux` 均 0 条，`eunomia` 仅 1 条为 `tomedwrds` 的 `Jev-Enomics: Accuracy, Confidence, Cost`（2026-12-14，同名词源、与项目无关）。
- X（访客态）：计数只能从 `aria-label` 读（`innerText` 只有 Views 命中）。Lean 帖 `2122736534206181608` = 2 回复 / 4 转发 / 20 赞 / 8 收藏 / 2,037 浏览；GPU 帖 `2122011756633665955` = 1 回复 / 31 赞 / 9 收藏 / 1,104 浏览；两者与 12-15 完全持平。个人页 1,897 posts / 2,606 following / 1,974 followers。
- 站点抽查（直接 HTTP，逐条 200 + 自指 canonical；路径按字节拼接，不读回显）：`/tutorials/bpftrace-tutorial/`（13 H1 / 12 `pre`）、`/blog/2026-07-10/schedcp-agentic-linux-scheduler/`（1/6）、`/blog/2026-11-06/ai-lean-proof-checking-cost/`（1/7）、`/blog/2026-10-17/gthulhu-vllm-cpu-pressure/`（1/9）、`/blog/2026-09-24/qwen3-ebpf-in-kernel-inference/`（1/5）、`/tutorials/xpu/flamegraph/`（1/11、25 `pre`）。
- 站点侧缺陷逐字未变（不属巡检写权限）：`19-lsm-connect` 的 `16843009".`、`17-biopattern` 重复的 `compatibility issues with eBPF programs on different version`、`15-javagc` 的 `problem.In Linux` / `respectively.Finally`、`24-hide` 的 `Full source code: https:`；`/tutorials/xpu/flamegraph/` 仍渲染 `cupti/Cupti/index.html` 与 `cupti/Cupti/r_main.html`，本轮 NVIDIA 侧复测 `docs.nvidia.com/cupti/Cupti/index.html` 与 `…/Cupti/r_main.html` 为 404，而 `…/cupti/index.html` 与 `…/cupti/api/group__CUPTI__ACTIVITY__API.html` 为 200。一行改动归内容 lane，位置 `docs/tutorials/xpu/flamegraph/README.md:713-714`。

## Ledger

- `platforms/medium.json`：`last_checked` 2026-12-15 -> 2026-12-16；新增 3 条 `browser_observations`（登出态五篇 DOM + RSS、`/me/stories` 登出壳的更正、账号 30 story id 的对账缺口）；`pending_verification` 第 3 条改写为「两篇新文已确认自指 canonical，Medium 侧剩余项全部卡在操作员登录」。
- `platforms/devto.json`：`last_checked` 2026-12-15 -> 2026-12-16；新增 2 条（`55ne` 12-16 读数 + 广告标题排除口径；`/dashboard` 仍登出 + 免登录通道无候选的枚举）。
- `platforms/hackernews.json`：`last_checked` 2026-12-15 -> 2026-12-16；新增 1 条（Firebase 取分 + Algolia epoch 过滤口径与 0 条第三方 echo）。
- `published.md`：`Last checked` -> 2026-12-16（LF 保持）；Medium 表格里 `0f0a7e11dd73`、`7c5f45691ebd`、`d8c070b5bd42`、`5001bb9afab6`、`59aff1cc69a5` 五行各追加 12-16 复核结论（两条 H1 DOM 缺口关闭、两条 canonical 确认、裸 Mermaid 保持、Gthulhu 漂移保持）。
- `not-published.md`：`Last checked` -> 2026-12-16（CRLF 保持，实测全文换行均为 CRLF）；在历史注记顶部加一条 12-16 说明：覆盖数字不变，只更正 Medium 编辑面性质与 canonical 口径。
- `sources.json` 的 `last_checked` 与 `.github/publisher/media/README.md:3` 同步推进到 2026-12-16；`python3 .github/publisher/media/check_media_ledger.py` **exit 0**。
- 覆盖度本轮不变：Medium 70/128（78 条 confirmed entries）、DEV 88/128、知乎 68/112、掘金 78/112、X 5/128、LinkedIn 11/128。
- `draft/plan/publishing-queue.zh.md`：新增 `### 2026-12-16 排期（LA 时区）`、更新时间 -> 2026-12-16；23 条知乎任务保持 `阻塞`，未改动任何队列行状态。
- 未改动的平台台账：`x.json`（`last_checked` 2026-11-16）、`linkedin.json`（2026-08-26）、`zhihu.json` / `juejin.json`（2026-11-07）、`reddit.json`（2026-07-19）。这是既有口径：X 的公开计数与个人主页粉丝数只写进 `community-feedback.md` 的 checkpoint，不当作台账发布证据；知乎/掘金/领英本轮同样是登出态，没有新的可登记事实。

## 下一步

1. Medium 编辑器侧三件事全部只需一次操作员登录：`59aff1cc69a5` 的改版前正文重写、`5001bb9afab6` 的 `flowchart TD` 与 `d8c070b5bd42` 的 `flowchart LR` 两块裸 Mermaid（Medium 不渲染 Mermaid，属观感项）、以及 `0f0a7e11dd73` 与 `7c5f45691ebd` 的 `canonical_url` 字段（终止「每一发 API 发布都自指 canonical」的序列还需改 `publish.py` 载荷）。
2. Medium 台账按账号页 30 个 story id 重建映射：优先 23 篇已在 DEV 发布过的英文教程，它们最可能已有 Medium 副本而只是台账未登记。
3. 知乎登录恢复后从首条 `排队` 任务继续（`docs/blog/posts/agentcgroup-characterization.zh.md`，沿用 `draft/media/2026-09-02/agentcgroup-characterization/zhihu.md`）。
4. 关注 SchedCP（2026-12-14）与 lean-proofs（2026-12-13）两篇的首个第三方 echo：本轮 Algolia epoch 过滤与 Bing 近一周均为 0 条第三方。
5. 定时 `publish-posts`：GitHub 在 2026-12-15 未产生 schedule 运行，与 12-08 记的「cron 未触发」同类；`posts_queue.txt` 为空所以无损失，若下一次周二仍无 schedule，需在 workflow 侧查触发器而不是查队列。
6. harness 侧 `omp.browser.headless` broker 的 `exit=21` 连续第 2 轮，`web_search` 全 provider 受影响；可见 Chromium 无需修复。
7. 留存两条复核口径：URL 断言走字节（回显会把 `/` 显示成 `-`）；平台计数与线程文本回官方端点（Firebase / DEV API）取原文，不读渲染文本或记忆。
