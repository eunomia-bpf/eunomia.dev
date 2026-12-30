# 2026-12-14 内容巡检

- 模式：手动巡检（用户调用 `eunomia-content-patrol` 逐条执行），`2026-12-14T00:00–00:35Z`（+08 12-14 08:00–08:35）= LA `2026-12-13 16:00–16:35 PST`。
- 子技能：`eunomia-social-radar`（本日 checkpoint 已写入 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-14`，此处不复制）、`medium-publisher`（发布 + 正文对账 + ledger）。

## 发布

- 发布一条 Medium：`docs/blog/posts/schedcp-agentic-os.md` -> <https://medium.com/@yunwei356/can-an-ai-agent-tune-the-linux-scheduler-inside-schedcp-and-sched-agent-0f0a7e11dd73>（story id `0f0a7e11dd73`，`2026-12-14T00:09:04Z` = LA `2026-12-13 16:09:04 PST` = +08 12-14 08:09:04，tag `ai`/`linux`/`ebpf`，`publishStatus: public`，`canonicalUrl: ""`）。由 `publish-posts` workflow run 49182794490（`platforms=medium`、`publish_count=1`、`draft_only=false`）完成，准备稿 `draft/media/2026-12-14/schedcp-agentic-os/medium-upload.md`，发布记录同目录 `medium.md`。
- 授权依据：任务不是 `排队` 行。本轮队列只有 23 条知乎 `排队` 行且知乎平台级 `阻塞`；`draft/plan/README.zh.md` 规定「Medium 和 DEV 只处理 ledger 确认缺失的英文长文」，而 `not-published.md` 的 2026-11-06 那条明确写着该源「its Medium copy is still unpublished」，`check_media_ledger.py --show-missing --platform medium` 也列出它，12-13 的 run-log 已把它列为下一个缺口。先例：2026-10-31 与 2026-12-13 两条 Medium「巡检补入」行。发布前三重查重：`medium.json` 的 `published`（10 条）与 `confirmed_source_urls`（66 条）都无该 `source_path`；`published.md` 中该精确标题只有 DEV 的 `devto-4cj0` 一行；官方 RSS 10 条条目（覆盖 2026-07-15..12-13）无 SchedCP 标题。
- 额度口径：`2026-12-14T00:09:04Z` = LA `2026-12-13 16:09:04 PST`，用掉 **LA 12-13 正常额度**（当日此前无其它发布）。LA 12-01 补发缺口仍 1 条待核销：Medium 同日不重复发布，其余平台本轮全部不可执行（知乎/掘金/DEV/LinkedIn/X 掉登录，HN/Lobsters/小红书覆盖 0 且无 `排队` 行）。
- 准备稿构成：源文（72 行 / 13,767 字节，`date: 2026-07-10`，`slug: schedcp-agentic-linux-scheduler`）逐字副本 + 两处机械改动——(1) 第 9 行重复一次 H1；(2) 第 31 行图片 `imgs/schedcp-design.png` 改为 `https://eunomia.dev/_content-assets/docs/blog/posts/imgs/schedcp-design.png`（发布前实测 200，`image/png`，181,486 字节）。本篇 0 表格、0 Mermaid、0 代码围栏、1 图、4 条 References 外链，因此 `5001bb9afab6`（裸 Mermaid）与 `d8c070b5bd42`（表格散文本 + 死相对论文链接）两类 API 导入缺陷不适用。本地 dry-run（`prepare_post`）：`title` 为精确源标题、`content` 13,513 字符 / 1,830 词、以 1 个 H1 开头。
- 正文对账（发布后，渠道 = 官方 RSS）：`medium.com/feed/@yunwei356` 200 且不带验证墙，条目在发布后约 7 分钟出现（第 1 次轮询 00:16:02Z 未到、第 2 次 00:16:42Z 已到）：精确标题、pubDate `Mon, 14 Dec 2026 00:09:04 GMT`（与 API `publishedAt` 一致）、分类 `ai`/`linux`/`ebpf`。正文 1,821 词 vs 送出 1,830 词，`difflib` 字符相似比 **0.9914**，39 处差异块全部是机械变换：两个 H1 副本被取作故事标题而不出现在正文、`<!-- more -->` 被导入丢弃、ASCII `'`/`"` 变排版引号、行内 `code` 之后多出空格。渲染形状：6 个 `<h4>`（对应源文 6 个 `##`，与同账号其它帖一致）、`<pre>` 0、表格 0、`<!--` 残留 0、Mermaid 残留 0。图片转存 `https://cdn-images-1.medium.com/max/788/0*R2vQRLHIRt7vJ7K3.png`（该 URL 需跟随重定向才 200；200 `image/png`，788x600 / 149,697 字节，源图同为 788x600 / 181,486 字节，alt `SchedCP control-plane design` 保留）。4 条外链 arXiv 2509.01245、`github.com/eunomia-bpf/schedcp`、`docs.kernel.org/scheduler/sched-ext.html`、`modelcontextprotocol.io` 全部 200。

## 真实异常与处置

- **CDP 9222 起始即失效（第 8 次复现）**：`/usr/local/bin/runuser` symlink 缺失导致 Chromium supervisor 无法起浏览器（此前清单 11-19/11-20/11-26/12-03/12-06/12-07/12-12）。处置：`sudo -n ln -sfn /usr/sbin/runuser /usr/local/bin/runuser`，supervisor 记 `Chromium ready on 127.0.0.1:9222, pid=43111`，`Chrome/146.0.7680.31`，本轮内未再失效。修复后全部页面检查与发布 QA 都在可见 profile 的标签 `patrol` 完成，已在 QA 后释放。
- **Medium 页面 DOM 级 QA 未获得（本轮唯一未闭合项）**：可见 Chrome 对 medium.com 的七次文档载入全部停在 `Just a moment...` / `Performing security verification`——新 story 四次（Rays `a698fef4fa7d6803`、`a698ff413bda6803`、`a698ffa01f7c6803`、`a698ffff2aba6803`）、`5001bb9afab6` 一次（`a69906ed9fb66803`）、`59aff1cc69a5` 一次（`a6990746ec656803`）、`/me/stories` 一次。页内始终没有 Turnstile 勾选框或 iframe 渲染出来，无可点击对象。承 12-08/12-12/12-13、逆 12-11（当天故事页可直接载入），属间歇拦截，不是修复闸门。处置：正文对账走官方 RSS（已完整、可复核），DOM 层对可见标题的复核记为待办，不记为通过。feed 正文不含标题文本是本账号 10 篇帖子的共同常态，不能据此判断标题缺失。
- 发布与队列清理正常：commit `4ab16d6118e` 推入队列行前 rebase 到 `origin/main`（含 `ccf7fe74f0c Update daily data brief [skip ci]` 等 3 条新提交），推送成功 `4ab16d6..209dd50`；run 49182794490 结论 success（job 17 秒、runner 立即领取），清空队列的 push 由机器人提交 `209dd502c4d` 落地，`posts_queue.txt` 已空，**未**出现 12-12 的 `(fetch first)` 拒绝。
- Medium 三项编辑器侧缺陷本轮仍只能记录、不能处理（全部需登录编辑器会话，本地无 `MEDIUM_API_KEY`）：`5001bb9afab6` 裸 Mermaid + canonical 自指、`59aff1cc69a5` 改版前正文 + 表格散文本 + 死相对链接、`d8c070b5bd42` 表格散文本 + 死相对论文链接。本篇 `canonicalUrl` 同样为空（`publish.py` 不发送 `canonical_url`）。
- 路由形式的再次确认：`sitemap.xml` 里本篇与 12-13 那篇的规范路由都是斜杠分段形式 `/blog/<年>/<月>/<日>/<slug>/`，`od -c` 与 `curl` 同轮取证为 200；短横合并形式 `/blog/2026-07-10/...` 是 404。本轮 `read`/`eval` 回显仍会把斜杠显示成短横，一度据此写出错误路由（12-13 run-log 已记录同类误判）；已把 `medium.md` 与 `community-feedback.md` 里两处日期路由改为逐字斜杠形式（用字节计数 `/` 与 `-` 的方式复核，不靠回显）。
- 会话状态（全部需用户登录，巡检不做登录）：知乎 `/creator` 落 `/signin?next=%2Fcreator`、无 `z_c0`（23 条任务平台级 `阻塞`）；掘金 `/creator/home` 落回 `https://juejin.cn/`；DEV `/dashboard` 落 `/magic_links/new`（本地无 `DEV_TO_API_KEY`）；LinkedIn 落 `/login`；X 无 `auth_token`；Medium `/me/stories` 命中验证墙。
- 工具层：`web_search` 仍不可用（startpage/duckduckgo 返回空，ecosia/google/mojeek 依赖已停的共享 browser daemon），发现走可见 Bing UI；X 的公开计数器只能在滚到帖子后由 `article [role="group"]` 的 `aria-label` 读到，DEV 个人页的 story 卡片不在 DOM 里，只有 `95 posts` 计数可读。

## 站点侧发现（不属巡检写权限）

- `/tutorials/xpu/flamegraph/` 的两条 NVIDIA 参考链接仍是死链并仍渲染在规范页上：`docs.nvidia.com/cupti/Cupti/index.html` 与 `docs.nvidia.com/cupti/Cupti/r_main.html#r_activity_api` 都返回 `Page Not Found`（第三条 `docs.nvidia.com/cupti/api/structCUpti__ActivityKernel8.html` 仍可解析）。属源文修复范围，承 12-12/12-13。
- 四个已知英文教程缺陷逐字未变：`19-lsm-connect` 渲染 `16843009".`；`17-biopattern` 重复 `compatibility issues with eBPF programs on different version` 两遍；`15-javagc` 有 `problem.In Linux` / `respectively.Finally`；`24-hide` 有 `Full source code: https:`。

## Ledger

- `platforms/medium.json`：`last_checked` 2026-12-13 -> 2026-12-14；`published` 新增 `medium-0f0a7e11dd73`（`status: confirmed`、`canonical_url: null`、`source_path`、tags、`checked_via: medium_api_publish_then_official_rss_feed_check`）；`confirmed_source_urls` 新增 `docs/blog/posts/schedcp-agentic-os.md`（66 -> 67）；`browser_observations` 新增 12-14 条目（验证墙与 RSS 对账、图片转存、覆盖度与剩余缺口）。
- `sources.json` 的 `last_checked`、`published.md`/`not-published.md` 的 `Last checked`、`.github/publisher/media/README.md:3` 一并推进到 2026-12-14。`published.md` 的 Medium 段新增本篇（LF 保持）；`not-published.md` 的 2026-11-06 那条由「its Medium copy is still unpublished」改写为「Medium 副本已于 `2026-12-14T00:09:04Z` 发布、两平台均不再 pending，该 Medium 运行用掉 LA 12-13 正常额度」（CRLF 保持）。
- 覆盖度：Medium 69 -> 70/128（`published` 明细 10 -> 11 条、`confirmed_source_urls` 66 -> 67 条，checker 合并计为 78 条 confirmed entries）；DEV 88/128、知乎 68/112、掘金 78/112、X 5/128、LinkedIn 11/128 不变。`python3 .github/publisher/media/check_media_ledger.py` exit 0。
- `draft/plan/publishing-queue.zh.md`：新增 `### 2026-12-14 排期（LA 时区）`、更新时间 -> 2026-12-14、「当前状态」新增本篇已核定行、「剩余队列」那条改写为 Medium 两条缺口（12-13、12-14）均已关闭且暂无候选。23 条知乎任务保持 `阻塞`。
- `.agents/skills/medium-publisher/SKILL.md`：Browser QA 段补两条 shell 侧机制——`cdn-images-1.medium.com/max/...` 对裸 URL 返 `301`、对不带浏览器 UA 的请求返 `403`，须跟随重定向并带 UA 才不误判图片失败；官方 feed 需要数分钟才收录新帖（本篇发布后约 7 分钟出现），单次轮询为空不构成发布失败的证据。
- `.github/publisher/media/community-feedback.md`：`## Monitoring Log` 顶部新增 `### 2026-12-14` checkpoint（radar 范围与计时、DEV `55ne`/`552l`、HN 与 algolia、X 计数与主页增量、Bing 无 echo、会话状态、两条 CUPTI 死链与四个源缺陷、下一个 checkpoint），未复制进本文件。

## 下一步

1. Medium 侧已无 ledger 确认的 2026+ 英文长文缺口可补：剩余未映射英文博客只有 `docs/blog/posts/agent-work-unit.md`（`tags: daily-analysis`/`research`，属 daily-report 研究工作流，巡检从不发布）与 `docs/blog/posts/agentpprof-semantic-flamegraph.md`（AgentPProf `暂停`，`暂停` 不授权发布）。因此「巡检补入 Medium」这条路本轮起暂无候选，下一次巡检若知乎仍未登录则本轮无发布可做。
2. 知乎登录恢复后从首条 `排队` 任务继续（`docs/blog/posts/agentcgroup-characterization.zh.md`，沿用 `draft/media/2026-09-02/agentcgroup-characterization/zhihu.md`）。
3. Medium 三项编辑器缺陷（裸 Mermaid、改版前正文、表格散文本 + 死相对链接）与本篇及 `7c5f45691ebd` 的 `canonical_url` 都需用户在该可见 profile 登录 Medium 后由编辑器处理；X 账号侧指标需 X 登录。
4. 复核项：profile 持有 Medium 会话后重读 `5001bb9afab6`/`59aff1cc69a5` 并补本篇的 DOM 标题复核；DEV `55ne` 过 72h 后复测；关注 SchedCP 与 lean-proofs 两篇的首个第三方 echo；下一次 DEV 发布的 canonical 自指将是第 33 次，修 `publish.py` 的 `canonical_url` 载荷才能终止该序列。
5. 定时 `publish-posts` 下次周二 12-15 运行；`posts_queue.txt` 已空、DEV 无候选，空转无影响。
