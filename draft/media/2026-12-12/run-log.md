# 2026-12-12 内容巡检

- 模式：手动巡检（用户调用 `eunomia-content-patrol` 逐条执行），`2026-12-12T00:02–04:20Z`（+08 12-12 08:02–12:20）= LA `2026-12-11 16:02–20:20 PST`（含发布等待 GitHub runner 的 02:55–04:07Z）。
- 子技能：`eunomia-social-radar`（本日 checkpoint 已写入 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-12`，此处不复制）、`devto-publisher`（发布 + 公开页 QA + ledger）。

## 发布

- 发布一条 DEV：`docs/tutorials/xpu/flamegraph/README.md` -> <https://dev.to/yunwei37/ebpf-by-example-building-a-gpu-flamegraph-profiler-with-cupti-55ne>（article id 5244715，`2026-12-12T04:06:53Z`，tag `ebpf`/`gpu`/`kernel`，reading_time 34，`cover_image` null，QA 时 0 反应 0 评论）。由 `publish-posts` workflow run 48922040038（`PUBLISH_PLATFORMS=devto`、`publish_count=1`、`draft_only=false`）完成，准备稿 `draft/media/2026-12-12/xpu-flamegraph/devto.md`。
- 授权依据：任务不是 `排队` 行。队列「当前状态」原写「英文 tutorial 的 DEV 映射已补齐，DEV 暂无候选缺口」，本轮核定该说法是错的：`devto.json` 映射 87 篇，`docs/tutorials/xpu/flamegraph/README.md` 既不在 `published` 也不在 `confirmed_source_urls`，DEV 公开 API 94 篇里无 `flame`/`cupti`/`profiler` 标题。2026-11-14..12-04 的 DEV 巡检每次都直接发布最早的 tutorial 缺口、也没有 `排队` 行，本轮沿用该先例，用的是 LA 12-11 的正常额度（当日此前无发布）。
- 额度口径：`2026-12-12T04:06:53Z` = LA `2026-12-11 20:06 PST`，用掉 **LA 12-11 正常额度**；LA 12-01 补发缺口仍 1 条待核销（同一平台同日不重复发布）。
- 准备稿构成：源文逐字节副本减去第 11 行图片 `![Qwen3 LLM Inference Flamegraph](qwen3_flamegraph.svg)`，并修复第 712–713 行两个死链；727 行 / 61,057 字节、25 个代码块（22 个带 `bash`/`c`/`cpp`/`python` 标签 + 3 个无标签）、围栏配对、标题（围栏外）1 H1 / 11 H2 / 17 H3 / 5 H4、0 图片、0 表格、0 中日韩字符、23 条唯一外链。
- 省略图片行的理由：该 `.svg` 被 `docs/tutorials/xpu/flamegraph/.gitignore` 的 `*.svg` 规则忽略、仓库内未跟踪，`/tutorials/xpu/flamegraph/qwen3_flamegraph.svg` 与 `/zh/` 站点页都 404；上游虽有原始文件（`…/master/src/xpu/flamegraph/qwen3_flamegraph.svg`，1200×214、18,774 字节），但 DEV 把正文图片一律经 `media2.dev.to/dynamic/image/…format=auto/` 代理，该代理对裸 SVG 返回 `image/webp` 却携带原始 SVG 字节，Chromium 拒绝解码（本轮可见浏览器再次实测 `naturalWidth 0`）；预包 `format=png` 可解码但 DEV 外层会按自己的画布改写尺寸。已发布的 DEV 帖 0 篇含图片，省略与 2026-10-19 中文稿（`draft/media/2026-10-19/run-log.md:7`）保持同一做法与同一理由。
- 死链修复只落在准备稿：源文第 713–714 行 `docs.nvidia.com/cupti/Cupti/index.html` 与 `…/cupti/Cupti/r_main.html#r_activity_api` 在本地源文、上游 `bpf-developer-tutorial` 以及线上站点页 `https://eunomia.dev/tutorials/xpu/flamegraph/` 都渲染成 404；准备稿改为可见浏览器实测 200 的 `https://docs.nvidia.com/cupti/index.html`（标题 `CUPTI — Cupti`）与 `https://docs.nvidia.com/cupti/api/group__CUPTI__ACTIVITY__API.html`（标题 `6.1. CUPTI Activity API — Cupti`）。**英文与中文源文均未改动**（不属巡检范围），因此这两个死链仍留在站点规范页上。其余 21 条外链全部 200。
- 公开页 QA（发布后，可见 Chrome）：`body_markdown` 60,999 字符 = 准备稿去标题 H1 后逐字相同，差异只有 DEV 给 3 个无标签围栏机械加的 `plaintext`（准备稿 483/581/624 行）与被截掉的一个结尾换行；其余 22 个围栏保留标签（`bash` 高亮为 `shell`）。可见页 1 个精确标题 h1、正文 H2 11 个（另有两条 DEV 自己的推广 H2）、17 H3 / 5 H4（与站点页计数一致）、25 个 `pre`、0 泄漏围栏、正文 0 图片（`qwen3_flamegraph.svg` 只出现在 5 处命令/文件名文本里）、0 表格、tag 芯片 `#ebpf #gpu #kernel`、`Top comments (0)`、canonical 自指（第 32 次，上游 `media-publisher` 不转发 `canonical_url`，根因不变）、结尾完整（`Complete source code including the eBPF profiler…`）。标签取自已发布的同系列 xpu 帖（article 2990164 / `docs/tutorials/xpu/gpu-kernel-driver/README.md`，tag `ebpf, gpu, kernel`），因此本篇刻意不带 `tutorial`/`linux`。

## 真实异常与处置

- GitHub 托管 runner 积压（本轮唯一发布阻塞，非仓库缺陷）：首次 dispatch run 48914013835 排队 78 分钟无 runner（`actions/runners` 返回 `total_count: 0`；同期 `bpftime` 的 PR run 与本仓库多个 PR/push run 也在排队）。因 workflow checkout 的是创建时的 `head_sha`，而准备稿发现两个死链待修，故取消该 run（结论 `cancelled`），修复提交 `e0754749e3f` 推送后重新 dispatch（run 48922040038，`headSha e0754749e3f…`）。取消前后 DEV 公开 API 精确标题重复均为 0，未产生重复发布。job 于 `04:06:51Z` 起、约 2 秒返回 `success: true`。
- workflow 末尾清空队列的 push 被拒：`error: atomic push failed for ref refs/heads/main. status: 5 / ! [rejected] HEAD -> main (fetch first)`，因为排队期间 `main` 被 `845178da27e` 推进。发布已成功，run 结论却是 `failure`，队列行仍留在 `main`；本轮由本地删除队列行，**未**再 dispatch 重试（再跑一次会二次发布）。这两条已写入 `.agents/skills/devto-publisher/SKILL.md`。
- 浏览器栈在同一次运行内两次失效：`/usr/local/bin/runuser` 缺失（该类故障第 7 次复现，此前清单 2026-11-19/11-20/11-26/12-03/12-06/12-07）。两次都用同一修法 `sudo -n ln -sfn /usr/sbin/runuser /usr/local/bin/runuser`，修复后得到 `Chromium ready on 127.0.0.1:9222`（先 `pid=23316`；约十分钟后 supervisor 日志从空文件重启、同一 symlink 再次丢失，再修复后 `pid=1294`）。supervisor 日志随 supervisor 重启清空，故单次日志文件不能证明「没发生过故障」。
- Medium 相对 12-11 反转：首页可载入，但 `/me/stories` 与两篇缺陷帖（`5001bb9afab6`、`59aff1cc69a5`）重新落在 Cloudflare `Just a moment...`，两项已知缺陷本轮无法复核。
- 站外 echo 目标失效：Bing 带引号 `"eunomia.dev"` 近一周 4 条命中，其中两处第三方目标今已失效——`blog.crazytaxii.com/posts/eBPF_capturing_ssl_plain_text/` 404、`zebian.hatenablog.com/entry/2024-05-16/004931` 返回 “Entry is not found”。`web_search` 各 provider 本轮仍不可用。
- 会话状态：知乎 `/creator` 无 `z_c0`（23 条任务平台级 `阻塞`）、掘金 `/creator/home` 掉登录、DEV `/dashboard` 落 `/magic_links/new`（本地无 `DEV_TO_API_KEY`，secret-backed workflow 仍是唯一 DEV 通道）、LinkedIn `/in/yunwei37` 落 `/authwall`、X 无 `auth_token`。本轮浏览器标签 `patrol` 已在发布 QA 后释放。

## Ledger

- `platforms/devto.json`：`last_checked` -> 2026-12-12；`published` 新增 `devto-55ne`；`confirmed_source_urls` 新增 `docs/tutorials/xpu/flamegraph/README.md`；`browser_observations` 新增 12-12 条目；`pending_verification` 的 canonical 连续计数 31 -> 32 并把新 id 放首位，SVG 那条补上 12-12 复测。
- `sources.json` 的 `last_checked` 与 `published.md`/`not-published.md` 的 `Last checked` 一并推进到 2026-12-12（checker 要求汇总日期不早于任一平台的 `last_checked`）。`published.md` 的 DEV 段落追加「发布后数分钟列表仍 94 篇且不含 5244715」，`not-published.md` 记录该缺口关闭与剩余 5 个非候选英文 tutorial 的分类。
- 覆盖度：DEV 87 -> 88/128；Medium 68/128、知乎 68/112、掘金 78/112、X 5/128、LinkedIn 11/128 不变。`python3 .github/publisher/media/check_media_ledger.py` exit 0。
- `.agents/skills/devto-publisher/SKILL.md`：补两条 workflow 事实——dispatch 后的 run 固定 checkout 创建时的 `head_sha`（改稿须取消再 dispatch）；清空队列的 push 可能因 `main` 前进而被拒（发布已成功，本地删队列行，勿重试 dispatch）。

## 下一步

1. 知乎登录恢复后执行首条 `排队` 知乎任务（`docs/blog/posts/agentcgroup-characterization.zh.md`，沿用 `draft/media/2026-09-02/agentcgroup-characterization/zhihu.md`）。
2. Medium 两项缺陷与 X 账号侧指标都需用户在该可见 profile 登录后才能处理；HN 无待办（`50755000` 的动机提问已在帖内由用户本人回答）。
3. 英文 tutorial 的 DEV 映射至此真正补齐（剩余 5 个未映射项均为目录/参考页或已发布 tutorial 的子页面），DEV 侧后续只剩 DEV 会话与 `media-publisher` 不转发 `canonical_url` 这一上游缺陷。
