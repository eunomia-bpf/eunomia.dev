# 2026-12-04 · 手动巡检运行日志（LA 12-04 额度）

## 时区与额度

- 本次运行时间：2026-12-04（+08 下午），发布时刻 `2026-12-04T09:53:41Z` = LA `2026-12-04 01:53 PST`，用掉 **LA 12-04 正常额度**；LA 12-01 补发缺口仍 1 条待核销（今日唯一有资格平台为 DEV，已按常规额度发布）。
- 调度背景：每日 03:40 UTC 的定时 `publish-posts` 周二 12-08 才会运行；12-04（周五）不在计划内，按 2026-10-15 运行日志记录的手动路径执行（写队列 -> commit -> `gh workflow run`）。

## 发布：DEV `bpftrace-tutorial`

- 候选确认：`devto.json` 的 `published` 明细与映射 `confirmed_source_urls` 均无 `bpftrace-tutorial` 行；昨夜（12-03）运行日志给出的下一候选即本篇。
- 源文状态：`docs/tutorials/bpftrace-tutorial/README.md`（sha256 `08b3ecdb726ee9f96884f5469544ec1de3ff7dcbabdf0f892d192adbb75fa50f6`）与上游 `bpf-developer-tutorial` 的 `src/bpftrace-tutorial/README.md` sha256 一致，逐字节相同，**本篇无需修**；准备稿取 verbatim 副本 `draft/media/2026-12-04/bpftrace-tutorial/devto.md`（17,511 字节）。全篇只有 H1（标题 + `# Lesson 1..12`），无 `##`/`###`；12 个无标签围栏；0 图片、0 表格、0 相对链接。
- 查重：DEV 公开 API `articles?username=yunwei37&per_page=100` 93 篇中按精确标题/前缀检索 `bpftrace`/`one-liner tutorial` 均 0 命中，无重复发布。
- 队列与触发：`posts_queue.txt` 写入 1 条（`{"path": "draft/media/2026-12-04/bpftrace-tutorial/devto.md", "tags": ["ebpf", "linux", "tutorial", "kernel"]}`）-> commit `948374b499c` 推送 `main`（推送前 rebase，无竞争提交）-> `gh workflow run publish-posts.yml -f platforms=devto -f publish_count=1 -f draft_only=false`。
- 发布结果：run 47310741139 成功（约 21 秒），article id 5182707，标题 `The bpftrace One-Liner Tutorial`，URL <https://dev.to/yunwei37/the-bpftrace-one-liner-tutorial-552l>，tag `ebpf`/`linux`/`tutorial`/`kernel`，reading_time 8；workflow 随后推送 `26fde8bda31` 清空队列。
- 公开对账：`body_markdown`（17,509 字符）与去 H1 准备稿逐字相同，唯 DEV 给全部 12 个无标签围栏机械加 `bpf` 标签（色彩器无 `bpf` 语言类，页面不显示 language class），再减 DEV 截掉的结尾换行；可见页 1 精确标题 h1、12 个课节 H1、0 H2/H3/H4、12 `pre`、0 泄漏围栏、4 tag 芯片、`Top comments (0)`、结尾完整、正文外链（man 页、DTrace 教程、dcsnoop、reference guide）均 200；DEV 覆盖 86 -> 87/128。

## 会话与通道

- 知乎：本次实测 `cookie d_c0` 存在（expiry 2028-12-21，正常未登录也种）、`z_c0` 不存在，`/creator` 仍落 `/signin?next=%2Fcreator`，23 条知乎任务仍平台级 `阻塞`。
- 掘金：`sessionid_ss`/`store:country_code`/`et_t`/`TEA_CACHE` 四键次日仍在 drawer cookie 里（连续第二天，会话存活性上升），`d_c0`/`uid` 等 web 通用键缺失；掘金队列任务为 0，恢复与否不影响发布。
- Medium：仍无 `MEDIUM_API_KEY`，维持不可发布。LinkedIn：`/in/yunwei37` 仍落 `/authwall`。DEV 自身 web 会话掉登录，secret-backed workflow 仍是唯一 DEV 通道。
- X：`@yunwei37` 已登录；快照（未含 DEV 新文）：Lean 12-02 推文 1,966 views / 18 likes / 4 reposts / 8 bookmarks / 2 replies（回复未变，均为观点，无需回应）；GPU-server 12-02 推文 1,052 views / 30 likes / 9 bookmarks / 1 reply（回复未变，无需回应）；profile 1,830 posts。
- HN：`search_by_date` 全量 36 hits；新第三方 echo——org 仓库 `eunomia-bpf/ebpfos` 的 HN story [50755000](https://news.ycombinator.com/item?id=50755000)（`matt_d`，2026-12-04，4 分 0 评论，标题即 ebpfos README H1 `EaF: eBPFFrame: ...`）。HN 搜索视窗只看 10 条，不算旧 echo 消失。
- 浏览器栈：CDP 9222 起始即健康（`Chromium ready on 127.0.0.1:9222, pid=41358`），全程无需 `runuser` 修复；所有登录/公开页操作按上级 skill 的 `browser` 交互走 `app.cdp_url` 附着可见 Chrome。

## 记账与遗留

- 账本更新：`platforms/devto.json`（last_checked、published 行 `devto-552l`、映射、browser_observations、pending 计数三十->三十一）、`sources.json` 日期、`published.md`/`not-published.md`（DEV 候选映射至此补齐）、队列 12-04 节 + 汇总行、`community-feedback.md` 12-04 座标。
- 遗留（未修，已记账）：canonical 自指连续第三十一次，根因在 `media-publisher`；DEV 分钟级作者-列表滞后复现（发布数分钟后 `/articles` 仍 93 篇不含 5182707，per-article 端点与公开页为发布证据）；`check_media_ledger.py` 的 DEV 覆盖 87/128 解析正常，exit 0。
- 下一步：LA 12-05 的 DEV 额度无候选（英文 tutorial 映射已补齐）；知乎 23 条保持阻塞，待 Zhihu 会话恢复后按队列处理。
