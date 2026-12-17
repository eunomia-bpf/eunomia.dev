# 2026-12-17 巡检运行记录

- 模式：手动巡检（用户调用 `eunomia-content-patrol`），开窗 `2026-12-17T00:01Z`（LA `2026-12-16 16:01 PST`）。本轮调用的子技能只有 `eunomia-social-radar`；没有任何 publisher 技能被调用，因为本轮没有可发布的任务。
- 结果：**未发布任何内容，可执行任务 0**。`.github/publisher/posts_queue.txt` 在 `origin/main` 上是 0 字节；队列文件里的 `待办`/`排队` 行仍然全部属于知乎（23 条），而知乎平台级 `阻塞`。因此不新增队列行、不核销额度、不改任何行状态。
- 本轮写入的公开 URL：无。

## 阻塞与缺条件（精确）

| 平台 | 观测 | 缺条件 |
| --- | --- | --- |
| 知乎 | `/creator` → `https://www.zhihu.com/signin?next=%2Fcreator` | 操作员在可见浏览器登录知乎 |
| 掘金 | `/creator/home` 落回 `juejin.cn/`，cookie 只有 `__tea_cookie_tokens_2608`/`_tea_utm_cache_2608`/`s_v_web_id`，导航为登录/注册 | 操作员登录掘金 |
| DEV | `/dashboard` → `/dev.to/magic_links/new` | 登录 DEV，或注入 `DEV_TO_API_KEY`（本 shell 两者皆无） |
| LinkedIn | `/feed/` → `/uas/login?session_redirect=…` | 操作员登录 LinkedIn |
| X | `/home` 为访客视图，无 `auth_token`/`ct0` | 操作员登录 X |
| Medium | `/me/stories` 返回 Cloudflare `Just a moment…`（Rays `a6b1b148daffc52e`/`a6b1b29a8f8ac52e`），同窗口 story 页在浏览器可正常渲染、直接 `curl` 同一 URL 是 `403 Attention Required!`；本地无 `MEDIUM_API_KEY` | 操作员登录 Medium（墙是间歇的，登录是唯一稳定的编辑器侧条件） |
| HN / Lobsters / 小红书 | 无 `排队` 行；HN `暂不发`、Lobsters 无账号、小红书 `阻塞` | 不适用 |
| AgentPProf 相关 | `暂停` | 操作员解除 `暂停` |

免登录的 Medium/DEV 长文补发通道已无候选：`blog_posts_en`（57 篇）中 Medium 已映射 30、DEV 已映射 35，两平台都未映射的 2026 年英文博客只有 `docs/blog/posts/agent-work-unit.md`（`tags: - daily-analysis`，daily-report 研究工作流，巡检从不发布）与 `docs/blog/posts/agentpprof-semantic-flamegraph.md`（`暂停`）。

## 本轮实质发现（细节见 `.github/publisher/media/community-feedback.md` 的 `### 2026-12-17`，不在此复制）

1. LinkedIn 存在一条无台账行的已发帖（activity `7528503602819149824`，URN 解出 `2026-11-17T17:05:31Z`），已补入 `linkedin.json`；这是「账号内容无台账映射」同一类问题。
2. 2026-12-14 Medium 文获得第一个第三方 echo（daily.dev，来源页标 "eunomia eBPF Blog"，302 回源站点文章，`0 Upvotes`、无评论），记入 `medium.json` 的 `third_party_mentions`，无待办回复。
3. Medium 编辑面回到 Cloudflare 墙，推翻 12-16 的「登出壳」读法；`medium.json` 第 3 条 `pending_verification` 已改为「墙或登出壳，两者都待登录」。
4. `publish-posts.yml` 的 cron 事实：触发器 `cron: '00 7 * * 2'` 与注释不符；三次 schedule 事件均不在声明的星期/时刻，2026-12-15（周二）无事件；成功 run `49703871474` 处理的是空队列（该 head 上队列 0 字节），因此不是发布。job 日志无 admin 权限（403），跳过原因仍未证。
5. **标签释放教训第 2 次复现（操作性）**：`browser.close({all: true})` 释放 6 个托管标签后，`GET /json` 仍列出 daily.dev 页面，须用 `GET /json/close/<targetId>` 才真的关闭；最后一个页面关闭后 Chromium 退出，supervisor 于 `2026-12-17 09:15:09` 重启（`pid=83949`），9222 上只剩 `chrome://newtab/`。结论：收尾必须复查 `/json`。

## 台账与门禁

- 改动文件：`.github/publisher/media/community-feedback.md`（新增 12-17 checkpoint）、`platforms/{medium,devto,hackernews,linkedin}.json`、`sources.json`、`published.md`（LF）、`not-published.md`（CRLF）、`.github/publisher/media/README.md`、`draft/plan/publishing-queue.zh.md`、本文件。
- `published.md` 的 LinkedIn 表补入该 2026-11-17 行，并把陈旧的覆盖句 `11 of 127` 修正为 `12 of 128`。
- `python3 .github/publisher/media/check_media_ledger.py` → exit 0（过程中曾因 `confirmed entry linkedin/… missing from the snapshot` 与 `snapshot last_checked … lags` 两次 exit 2，补快照行并推进汇总日期后归零——这正是该门禁的用途）。覆盖度仅 LinkedIn 11 → 12/128，其余平台不变。
- 未触碰内容文件；站点侧既有缺陷（四个英文教程文本缺陷、`/tutorials/xpu/flamegraph/` 的两条 CUPTI 404 链接）逐字未变，修复归内容 lane。

## 下一个具体动作

知乎登录后从首条 `排队` `docs/blog/posts/agentcgroup-characterization.zh.md` 继续；Medium 只剩 `0f0a7e11dd73` / `7c5f45691ebd` 的 `canonical_url` 字段与两处登录后编辑项；观察 2026-12-22（周二）`publish-posts.yml` 是否出现 schedule 事件；复看 daily.dev 来源页的 upvotes/评论。
