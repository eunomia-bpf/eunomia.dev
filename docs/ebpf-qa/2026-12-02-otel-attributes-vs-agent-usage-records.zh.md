# OpenTelemetry 能否承载代理用量记录需要的归属信息，答案的边界究竟在哪里？

**简短回答：** 常见场景下可以——所需的归属信息今天就一定能够放在一条日志记录上，其时间取操作完成时间，其资源属性标识模型与提供方，前提是用量计数器按已记录的许可发布（通过 OpenTelemetry 语义约定仓库基于代码的许可流程；在此之前，则放在应用自定义的属性命名空间下）。而对于 GenAI 约定没有定义、在其他地方也没有对应物的"计费级"字段——完整的 usage 块、账户维度、功能标识、以及对先前记录的完全重述的更正记录——一个独立的用量记录标准仍然是更合适的归属地，两者通过 `trace_id`/`span_id` 连接，而不是通过遥测管道。

本周一个新的代理用量记录开放标准 [AUDR](https://openaudr.dev/) 正在传播，围绕它的常见从业者问题就是上面这个：OpenTelemetry 现有的 GenAI 工作是否已经解决了这类标准要处理的归属问题，还是确实停留在可观测性层面？决定性的边界不在于 span 与记录之争，而在于每种信号模型在不违反语义约定指南、不落入许可范围之外的情况下，各能承载哪些要求。

## 今天的约定实际覆盖了什么

[GenAI 语义约定](https://github.com/open-telemetry/semantic-conventions-genai)为模型调用、代理和工具执行定义了 span、事件和指标。遥测这一侧确实覆盖良好：一次生成 span 可以携带操作名、提供方、请求与响应模型、token 计数和结束原因；有推荐使用的客户端与服务端指标；单次模型调用路径正在独立仓库中按版本逐步稳定。

但"归属"——即这一次操作向哪个账户、订阅或功能计费——恰好是这些约定一直刻意排除在受控属性命名空间之外的那类维度。应用可以把自定义属性挂在任何遥测项上，但稳定的、跨厂商的字段语义无法在客户端自行发明：按照语义约定指南，客户端定义的自定义层可以注册自己的命名空间，但只支持到 Beta 级，而且可能发生冲突。当下可行的选项是：

- 以无冲突前缀的命名空间、以资源属性或 span 属性的形式携带这些维度（指南正是为这种用途保留了非标准前缀）；
- 通过补充提案把该属性推进 GenAI 约定，这要求补齐稳定性、示例与需求级别，使新一代 GenAI 遥测属性做到采样安全且无冲突；
- 把归属完全放在遥测之外，仅以 W3C trace 与 span 身份作为键，账务系统之后再做关联。

每种选择今天都是安全的；第一种是多数网关产品在实践中的做法，第二种是让字段在全局范围内达到稳定状态的唯一路径。

## 数据与决策：更正、重试、幂等

第二个边界更难，它关于记录格式所强制的持久性规则，而可观测性管道对这些规则的处理方式完全不同。可观测性记录是采样：丢一条只是让 trace 变得粗糙，下游不会出错。账务记录是断言：如果两个组件独立描述同一次操作，账务系统必须合并两条观测、对重试去重，并以可审计的正确性应用唯一最终状态。用量记录规范正是这样处理的：
[规范](https://github.com/openaudr/audr/blob/main/spec/SPEC.md)定义了以 run 与 span 身份构成的合并键，来自不同组件、描述同一操作的记录在此键下合并；每条记录自带幂等键一次即可查重；更正记录必须来自同一组件并完全重述先前记录；缺失 environment 的记录在任何评级管道中都会被忽略。

可观测性管道也可以实现同样形状的数据处理策略——去重、重试、带事件时间戳的完成、归属——但 OTLP 传输并不要求任何一条，而 `span.status`、`error.type`、事件时间戳等钩子回答的是另一个问题（这次操作发生了什么），而不是谁在哪个部署环境中确定了计费维度这个问题。这些规则作为后端规则并不因此而不真实；这正是这类记录值得保有自己的规范的原因。GenAI 约定为"什么是一条约定"定义稳定性生命周期；用量记录规范为"什么是一笔可计费的声明"定义稳定性。二者分开各自推进，但连接点——事件的最终结果、run 上的错误码、最终成本——需要两侧在 sink 处保持一致。

## 两个社区都同意的边界

值得注意的是，双方在核心原则上是一致的。GenAI 约定已经有 `gen_ai.*` 的 token 与耗时指标，而规范仓库对计费相邻数据的指导一直鼓励把跨度所需的具体用量信息在需要规模化时间序列时移到指标中，而不是留在单事件注释里。用量记录是单次操作的事件，本来就不是直方图要表达的形状，所以从约定的指标重算用量属于标准的领地，而不是遥测管道的。反过来，用量记录标准免费获得传输层，并通过给每条记录附加 `run.trace_id`，它就能落在同一个 trace 旁边，而 trace 不必在遥测内部保留计费维度——把脱敏后的内容 token、采样与元数据字段挡在样本总体之外。

## 如何在真实管道上验证

- 运行一个已经发出当前 GenAI 约定的插桩，并按约定描述启用 `OTEL_SEMCONV_STABILITY_OPT_IN`，以覆盖旧属性集到新属性集之间的过渡期。
- 检查一条真实的生成 span 与一条 `invoke_agent` span：操作名、请求与响应模型属性存在且已填充；只在保留的无冲突命名空间下附加你的自定义归属属性，并确认它们能穿越 collector 管道。
- 观察 collector 的输出记录数：如果按操作流式记录一次生成事件，并同时插桩客户端与服务端，你会得到 token 用量直方图与耗时直方图；然后记录重建一条"每次操作可支付记录"所需的连接件——需要 run 与 span 身份、永不丢弃事件的稳定采样保证、以及合并与更正规则。这三者都不是属性，而是管道不变量。
- 在用量一侧，向管道送入一条缺少 `environment` 的探测事件，验证 sink 按（规范）将其拒绝或忽略；再用新 id、同一 emitter 发一条更正记录，确认账务视图只显示更正后的状态，因为 sink 按规范的去重与更正规则做了替换。

这个实测正好显示接缝：遥测携带来自同一批调用的 trace 与指标，而逐记录的账务管道携带归属、幂等与更正语义。

## 局限

GenAI 约定仍处于 Development 稳定性级别；今天做出的任何属性级决定都要预期在达到 Stable 前注册表会重塑它。反过来，用量记录标准只受自身版本约束（schema 有大版本拒绝与封闭对象），所以你依赖的接缝——`trace_id` 关联与你选定的自定义属性名——是你要跨两个独立版本化的工件维护的兼容性决策，而不是单一统一 schema。诚实的工程规则：可观测性走 OpenTelemetry，计费级归属记录放在规定了合并、去重与更正语义的记录格式里，用 W3C trace 与 span 标识符连接两者，而不是把归属重复进遥测属性。

## References

- [OpenTelemetry GenAI 语义约定（独立仓库）](https://github.com/open-telemetry/semantic-conventions-genai)
- [GenAI spans 规范](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)
- [GenAI 指标（v1.38.0）](https://github.com/open-telemetry/semantic-conventions/blob/v1.38.0/docs/gen-ai/gen-ai-metrics.md)
- [OpenTelemetry 语义约定组与属性命名指南](https://opentelemetry.io/docs/specs/semconv/general/naming/)
- [Agent Usage Detail Record 规范 v1.1.0](https://github.com/openaudr/audr/blob/main/spec/SPEC.md)
- [AUDR 项目站点](https://openaudr.dev/)
- [OpenInference 捐入 OpenTelemetry（插桩归属背景）](https://github.com/open-telemetry/donation-openinference)

## Community discussion today

Coverage for this run: the two archive-opted Slack workspaces, three allowlisted channels in total, were read through the approved read-only archive and held no message in the 24-hour window; the 7-day window held one slack message, which supplied the lead for today's question. The two allowlisted Discord workspaces, ten channels, remain inaccessible: the web client sits at its sign-in screen with no active session, so their activity is a coverage gap, not silence. The public r/eBPF page was not reachable this run, which is a second coverage gap, not a claim of quiet. The public bpf mailing-list archive was read as an ordinary web page through its plain listing and was busy; it was not the source of today's question, but its themes are summarized below.

**子程序共享迎来跟进与一次加载提速。** 本周早先版本的跨程序共享子程序系列更新到 v2，另有一个独立的三补丁跟进，把共享入口的重复校验限制到它们实际调用的函数上，并对每个全局函数只检查一次而不逐个入口检查。对从业者的边界与上周不变：加载期共享主要影响大型调度器或大型数据面，而调用方与被调用方校验决定的先后次序，正是该系列试图优化的点。参考公开列表上的共享子程序与加载检查系列。

**每任务递归计数从 RFC 走向跟进。** 检查可抢占程序中每任务递归的 v3 系列，现在有了面向 struct_ops 与 PREEMPT_RT 的明确跟进系列。其操作后果与原系列出现时讨论的一致：同一任务的再次进入是按全局还是按任务计费预算，决定了一次类代理的工具调用爆发是被当作递归还是独立工作处理。

**Arena 的工作面扩大：外部页导入与原子操作移植。** 一个 v3 系列让 BPF arena 导入外部内核页，LoongArch 增加 arena 原子操作支持；一个相关小修复在可写 arena 映射关闭时丢弃写活跃计数。把 arena 当共享暂存区的人得到的综合结论是：arena 内存正朝着可观测的、内核拥有的页面与真正的内存序支持推进，同时写活跃记账仍有需要修正的生命周期边缘。

**HID 与 uaccess 在失败路径上加固。** 一对 HID 修复针对设备事件缓冲区；一个 v2 系列让用户态访问辅助函数在调用方没有地址空间（`current->mm == NULL`）时拒绝并告警，关掉了一类内核缺页：BPF 辅助函数在根本无法有效访问用户内存的上下文里执行。这延续了 BPF/内核边界反复出现的同一规则：使一个用户指针有效是调用上下文的属性，假设它的辅助函数必须检查而不是假设。

**一次围绕 BPF 对象格式的工具讨论。** 一个非补丁主题询问构建围绕 BPF 对 ELF 格式使用的替代工具的帮助——即加载器文件格式。它对从业者重要，因为今天每个 BPF 工件都以带 BTF 的 ELF 对象传输，想要读取、转换或再生成这些对象的工具必须把 ELF 与重定位处理做对；现有 `bpftool` 与 `libbpf` 是这个格式事实上的参考实现。

**其余静默或不可访问。** 除今天问题背后那条 7 天窗口内的消息外，归档 Slack 频道在 24 小时窗口内没有讨论；Discord 工作区无法读取；r/eBPF 本次不可达。覆盖缺口处没有活动报告的，请读作缺口，而不是静默。
