Maintain public eunomia-bpf repositories in the eunomia-community-patrol Workspace. Read and follow AGENTS.md and .agents/skills/eunomia-community-patrol/SKILL.md.

Reminder; the skill decides (operator, 2026-12-14: “去看看有没有啥没解决的，确保都解决掉。”):
- Every run works every WARN item of the worklist, the carried-over ones included, not only what changed since the previous run.
- Every reported bug and every requested feature ends with a pull request linked from its issue, or, for a bug, a `false positive` label with the evidence. Where a repository requires a maintainer's agreement first, publish the design on the issue and ask for it.
- The run report lists every `bug_unresolved` item with the action taken on it.
- Review pull requests with one review subagent at a time, on disjoint PRs via read-only git refs/objects and without switching the shared working tree, so the whole run occupies at most 2 concurrent model streams; quality before volume (operator, 2026-12-18: “社区 review 也多个并行”; operator, 2026-12-26: “最大併發也要改成 5 要保證質量而不是大量”; operator, 2026-12-27: “eunomia-patrol 能不能把它調成 他頂多只能佔用2”).
