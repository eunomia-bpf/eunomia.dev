# 2026-12-11 内容巡检

- 模式：手动巡检（用户调用 `eunomia-content-patrol` 逐条执行），`2026-12-11T00:05–01:20Z`（+08 12-11 08:05–09:20）= LA `2026-12-10 16:05–17:20 PST`。
- 子技能：`eunomia-social-radar`（本日 checkpoint 已写入 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-11`，此处不复制）、`devto-publisher`（仅参考规则复核，未发布）。

## 发布

- 本轮无发布，无准备稿。队列 24 条未完成任务全部是知乎（23 `排队` + 1 `阻塞`），知乎平台级 `阻塞`；掘金 / Medium / DEV / LinkedIn / X 可执行任务为 0。
- LA 12-09、12-10 全天无可执行任务，按“没有可执行任务的日期不产生补发额度”不新增缺口；LA 12-01 补发缺口仍 1 条待核销。定时 `publish-posts` 下次周二 12-15 运行，队列为空。
- 候选核查：`docs/blog/posts/agentpprof-semantic-flamegraph.md` 确实没有 DEV 副本（`devto.json` 明细与 `confirmed_source_urls` 均无该行），但队列「当前状态」自 2026-07-23 起记 `暂停：AgentPProf 暂不进入发布队列`，`暂停` 不授权发布，故本轮未排入也未发布；`docs/tutorials/18-further-reading/README.md` 按 12-04 判定仍为目录/参考页，不发。DEV 公开 API 现有 94 篇，无同名重复。

## 阻塞与恢复条件

- 知乎：可见 Chrome `/creator` 落 `/signin?next=%2Fcreator`，cookie 无 `z_c0`；恢复条件仍是用户在该可见 profile 完成知乎登录，恢复后从 `docs/blog/posts/agentcgroup-characterization.zh.md` 继续。
- Medium：`MEDIUM_API_KEY` 不存在，`/me/stories` 渲染未登录 `No stories in draft.` 外壳（本轮无 Cloudflare 拦截）；`5001bb9afab6` 的 Mermaid 源码块与 canonical 自指、`59aff1cc69a5` 的改版前结构，都需用户在该可见 profile 登录 Medium 后用编辑器处理。
- DEV：web 会话掉登录（`/dashboard` 落 `/magic_links/new`），本地无 `DEV_TO_API_KEY`，secret-backed workflow 仍是唯一 DEV 通道。
- LinkedIn `/in/yunwei37` 落 `/authwall`；X 无 `auth_token`（公开帖页计数器可读，账号侧指标不可得）。

## 真实异常与复核

- 一次误报已纠正：带日期的博客路由只有斜杠分段形式存在。`https://eunomia.dev/blog/2026/06/24/agentpprof-semantic-flamegraph/` 连测 6 次全 200 且含正文与四张 SVG；短横合并形式 `/blog/2026-06-24/<slug>/` 连测 12 次全 404，`app/lib/content/route-paths.ts` 生成的是 `/blog/<年>/<月>/<日>/<slug>/`。站点无 404 故障，`app-static-pages.yml` 与部署未改动。根因是把工具输出里被折叠显示的 URL 当成原样 URL 使用（同型误判 2026-11-01 已记录一次）。`/`、`/blog/`、`/feed.xml`、`/sitemap.xml`、`/_content-assets/...`、`/tutorials/1-helloworld/` 均 200。
- DEV 外部 SVG 代理复测（可见 Chrome 内渲染实验）：`media2.dev.to/dynamic/image/…format=auto/<裸 SVG>` 仍解码失败（`naturalWidth 0`；gthulhu 副本 `5did` 公开页两张图今日仍 0×0），`format=png` 返回可解码图（1200×242 / 262 / 302）；把已预包 `format=png` 的 URL 再交给 DEV 外层 `format=auto` 包裹可解码，但外层会改写到 DEV 自己的画布（1200×262 源变 800×400，有裁切风险）。可复用结论已并入 `.agents/skills/devto-publisher/references/platform-preferences.md`。
- 浏览器栈：CDP 9222 起始即健康（`Chrome/146.0.7680.31`，承 12-07 修复的 `pid=25417`），`runuser` symlink 缺陷连续第二次未复现；本轮全部浏览器操作经 `app.cdp_url` 附着可见 Chrome，父会话本轮打开的 `patrol-*` 标签与图片测试标签均已释放。该可见窗口只暴露一个 page target，父子两个会话因此各自按顺序复用单标签并在每次观测前重读 URL（radar 侧记为单个 `radar-` 标签），未出现并发标签互相顶替。

## Ledger

- 覆盖度未变（本轮无发布、无全量账号审计），`published.md`/`not-published.md` 的 `Last checked` 与 `sources.json` 的 `last_checked` 保持 2026-12-04，DEV 87/128、Medium 68/128、知乎 68/112、掘金 78/112、X 5/128、LinkedIn 11/128 不变。缺陷记录按本轮实测更新了四处：`platforms/medium.json`（`medium-5001bb9afab6` 追加缺标题缺陷关闭说明、新增 `2026-12-11` browser observation、重写 Cloudflare 那条 `pending_verification`：拦截已不再是阻塞因素，改为用户登录，并修掉同一文件里两处写错的 canonical 日期——`/blog/2026/09/24/qwen3-ebpf-in-kernel-inference/` 曾被记成短横形式，实测斜杠分段形式才 200）、`platforms/devto.json`（SVG 代理那条 `pending_verification` 换成 12-11 复测数字）、`published.md:299`（同一缺陷关闭一句）、`.agents/skills/devto-publisher/references/platform-preferences.md`（SVG 规则补预包 `format=png` 与公开页裁切检查）。`python3 .github/publisher/media/check_media_ledger.py` exit 0。

## 下一步

1. 知乎登录恢复后执行首条 `排队` 知乎任务（`draft/media/2026-09-02/agentcgroup-characterization/zhihu.md`）。
2. Medium 两项缺陷需登录会话；X 登录后补测账号侧指标；HN 无待办。
3. 若要把 AgentPProf 英文源排入 DEV，需先由用户解除 `暂停`（本轮不自行改这条状态）。
