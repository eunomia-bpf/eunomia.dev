# 为什么智能体用量记录最终是独立的记录标准，而不是 OpenTelemetry GenAI 属性？

**简短回答：** 因为用量记录为计费所需的几样东西——作为必填状态的归因
（attribution）、带去重与更正语义的每条记录身份、精确到单次操作的使用量
负载、以及跨发射方的合并模型——在 OpenTelemetry GenAI 语义约定中并没有
要求级（requirement level）意义上的落点；而且约定的模型恰恰相反：
**使用量属于直方图指标的采样值，而不是为计费保留的逐条记录**。两个体系
确实有接缝（`gen_ai.*` 属性约定中的 provider/model 字段，以及 W3C trace id
这样的合并键），这些接缝值得任何记录标准借鉴，但在上游出现一个
要求级的计费归因字段之前，计费半边不会进入遥测模式。

这是本周围绕一个新的智能体用量记录开放标准——[Agent Usage Detail
Record（AUDR）
规范](https://github.com/openaudr/audr/blob/main/spec/SPEC.md)——反复出现的
实践者问题：既然 OpenTelemetry 的 GenAI 语义约定已经为模型调用提供了 span
和指标，为什么不把用量记录本身也放进 OpenTelemetry？答案在于两种格式描述
的是不同的东西：一种为诊断而采样、聚合；另一种必须每次计量操作恰好到达
一次，并携带让这一行可计费的归因字段。

## OpenTelemetry 能到达哪里，在哪里停下

当前 GenAI 约定把诊断路径覆盖得不错：

- 客户端与服务端生成 span 都存在，带有
  `gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`、
  `gen_ai.response.model`、token 计数、结束原因以及一组不断扩展的
  操作级属性。这些 span 属性大多仍标记为 Development 稳定性，这是一个
  关于未来变动的信号，而不是当前的阻塞。
- `gen_ai.client.token.usage` 指标定义明确表示它是 token 用量的直方图，
  以 `gen_ai.token.type` 为必需维度——刻意表达为指标，而不是逐次运行的
  记录。
- 要求级是有意义的：span 属性带有 Required、Conditionally Required、
  Recommended、Opt-In 等级别，凡低于 Required 的属性都可能合法地缺失。

这里面并没有让用量记录**可计费**的字段：

- GenAI 约定里没有任何必填的 account、subscription、feature、environment
  或成本归因维度；一个计费关键字段不能放在一个没有为它设 Required 级别的
  span 属性链上。语义约定的命名指引明确建议：应用自定义属性应以反向域名
  为前缀——也就是说它成为叠加在标准之上的私有约定，而不是标准本身。
- 没有去重或更正记录类型：span 没有表达"这条替换之前那条"的字段。建立在
  span 上的计费管线需要在规范之外自行定义重试、合并与更正规则。
- 没有跨发射方的合并键。GenAI span 树依赖 trace 内的父子关系；约定并不
  保证"harness 的 span"与"router 对同一次计量操作的 span"共享一个计费
  管线可以直接分组的键，除非各方约定一个自定义属性。

GenAI 的 `gen_ai.` 命名空间也为其保留属性设置了约束；要新增例如必填的
`gen_ai.account.id`，等于修改注册表本身，要走约定的要求级与兼容性机制——
这正是独立规范通过自持 schema 而绕开的那类工作。

## 用量记录与 span 实际在哪里相接

接缝真实但窄。记录格式可以带一个可选字段：底层被插桩调用的 W3C trace
id；AUDR 规范正是用 `run.trace_id` 这样做的，于是记录可以落在与该次计费
操作对应的 trace 旁边，而 trace 本身不携带计费维度。反过来，同时接收
span 与记录的 collector 可以为了看板把两条流连接起来，而两种格式都无需
定义对方。

上游仓库里针对 OpenAI Agents SDK 追踪处理器的适配提案也是这个形状：
在每个 span 之上**并行**发出一条记录，而不是取代 SDK 默认的导出器——
追踪处理器接口接收每个 agent、generation、function-tool 与 handoff span，
并把 trace id 与 span id 映射进记录的 `run.run_id` 与 `run.span_id` 字段。
这就是今天两个体系之间诚实的互操作形状：引用关联，而非字段统一。

## 如何在真实管线上验证

- 读 GenAI span 与指标约定表并核对要求级：注意哪些属性是 Required，哪些
  是"如果有"的 Conditionally Required，哪些是 Recommended——可发但永不
  保证在场。任何无法保证在场的属性都不是可以据以计费的归因键。
- 在语义约定注册表（或专用仓库的生成文档）中检索 `gen_ai` 命名空间下的
  account、subscription、environment 或更正字段：它们今天不在。
- 在自己的管线中发出一条生成 span，然后尝试表达"这是对之前那次操作的
  更正性重述"——span 层没有这种机制；更正是记录侧的操作，这正是记录格式
  中"以新 id 全量重述旧记录"与遥测重发形状不同的原因。
- 对比 harness、网关与 SDK 产生的用量记录数与你实际需要的计费行数；记录
  格式的去重键写在它的规范里，而 span 的等价物只会是一个自定义属性。

## 局限

这是两个持续演进的产物的快照：OpenTelemetry GenAI 约定还在经历稳定性
晋升，未来版本可能加入计费相邻属性或显式的用量事件信号，届时边界会移动；
AUDR 本身处于 1.x，其更正与去重语义也在演进。请把结论钉在你能在当前文档
中核实的要求级与合并/更正语义上，而不是钉在一个从不复查的固定判断上。

## References

- [Agent Usage Detail Record（AUDR）技术规范 v1.1.0](https://github.com/openaudr/audr/blob/main/spec/SPEC.md)
- [OpenTelemetry GenAI 语义约定专用仓库](https://github.com/open-telemetry/semantic-conventions-genai)
- [GenAI spans 规范](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)
- [GenAI 指标：`gen_ai.client.token.usage` 直方图（semantic-conventions v1.38.0）](https://github.com/open-telemetry/semantic-conventions/blob/v1.38.0/docs/gen-ai/gen-ai-metrics.md)
- [语义约定属性要求级](https://opentelemetry.io/docs/specs/semconv/general/attribute-requirement-level/)
- [语义约定属性命名指引（应用开发者前缀与保留命名空间）](https://github.com/open-telemetry/semantic-conventions/blob/main/docs/general/naming.md)
- [适配 issue：OpenAI Agents SDK 追踪处理器发出 AUDR 记录](https://github.com/openaudr/audr/issues/101)

## Community discussion today

本次运行的覆盖情况：两个启用归档的 Slack 工作区、共三个许可频道，已通过
批准的只读归档读取；24 小时窗口内所有许可频道均无消息，7 天窗口有一条
更早的消息，其后续追问——归因要求是否能在 OpenTelemetry 的事件模型内
满足，还是确实需要独立的记录标准——正是本期对照一手规范回答的问题，本页
跨两天承接了它。两个许可的 Discord 工作区、共十个频道，本次仍不可读：
可见的 Web 客户端没有活动会话，因此其活动是覆盖缺口，而不是"安静"的
断言。公开的 r/eBPF 页面本次可访问，但窗口内没有适合今日栏目的、未被
回答的实质技术问题。bpf 邮件列表归档按普通公开网页读取，本窗口安静；
相关的 OpenTelemetry GenAI 与 AUDR 规范页面作为问题的一手来源已读取。

**昨天的问题有一条实质性后续。**归档线程中的后续追问强调：用量记录的
归因部分并不特殊——用 OpenTelemetry 的术语说，一个带必填属性集定义的
事件负载已经能表达它——并追问还有什么使得独立的记录标准真正必要。从
一手文档看：GenAI 约定里的事件最终仍落在属性要求级上，而不是落在带
更正语义的逐条记录身份上；今天没有约定对应物的具体部分是计费记录信封
本身——每条发出记录的幂等键、把同一计费操作跨组件分组的合并键、以及
更正替换——而命名指引明确把公司自有字段导向反向域名前缀，这使它们成为
标准之上的私有约定而非可移植约定。这条追问正是本页上文记录的边界，它在
源社区仍是开放的讨论，而不是已定的规范抉择。

**其余安静或不可读。**启用归档的 Slack 频道在 24 小时窗口内没有消息；
窗口的这一部分是覆盖缺口，不是无声。两个 Discord 工作区无法读取。今日
的具名问题没有来自 Reddit 或邮件列表。凡覆盖缺口未提及活动之处，请读作
缺口，而非缺席。
