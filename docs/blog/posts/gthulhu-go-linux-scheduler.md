---
date: 2026-12-02
slug: gthulhu-go-linux-scheduler
description: Gthulhu now implements both halves of a sched_ext Linux scheduler in Go. This post walks through the user-space scheduler, the BPF half that TinyGo and tinybpf compile, and the Go-versus-C conventions that had to be fixed before the kernel would load it.
---

# Rewriting a Whole Linux Scheduler in Go: User Space and eBPF with Gthulhu and Qumun

> Author: [Ian Chen](https://www.linkedin.com/in/ian-chen-88b70b1aa/), Gthulhu

Since Linux 6.12, `sched_ext` lets us load a CPU scheduler as a BPF program instead of patching the kernel. Most `sched_ext` schedulers today pair a BPF program written in C with a user-space component written in C or Rust, as the schedulers in the [scx](https://github.com/sched-ext/scx) project do.

[Gthulhu](https://github.com/Gthulhu/Gthulhu) started from a different goal: let developers write a Linux scheduler in Go. The scheduling policy runs in a Go program in user space, and [Qumun](https://github.com/Gthulhu/qumun), our scheduler framework, connects it to the kernel. One piece was still C, though: Qumun's BPF program, a file of more than two thousand lines that forwards runnable tasks to user space and dispatches the decisions Go makes back to the kernel.

This week we rewrote that file in Go, so both halves of the scheduler are now Go. This post introduces the whole design, user space and BPF, and explains what it took to compile Go into a BPF scheduler the kernel accepts. The short version: Go's syntax was never the obstacle. The work was in the conventions that the C and BPF ecosystem takes for granted, and that Go and TinyGo do differently.

<!-- more -->

## How a user-space scheduler works with sched_ext

A `sched_ext` scheduler is a `struct_ops` map: a table of callbacks the kernel calls at scheduling events. `select_cpu` runs when a task wakes up and picks a CPU for it, `enqueue` runs when a task becomes runnable, `dispatch` runs when a CPU needs work, and `running`, `stopping`, `tick`, and others report what tasks are doing. The scheduler moves tasks into dispatch queues (DSQs), from which CPUs take the next task to run.

Qumun follows the user-space scheduling model of `scx_rustland_core`, on which its BPF half was based. The BPF callbacks do as little as possible: when a task becomes runnable, BPF sends it to user space, and when user space has decided where and when the task should run, BPF dispatches it. The policy itself, which task goes next, for how long, and on which CPU, lives in an ordinary Go program, where it can use Go's libraries, tests, and tooling.

The path a task takes looks like this:

```mermaid
flowchart LR
  A["Task becomes runnable"] --> B["BPF enqueue"]
  B --> C["queued ring buffer"]
  C --> D["Go scheduler loop"]
  D --> E["Select task, time slice, CPU"]
  E --> F["dispatched user ring buffer"]
  F --> G["BPF dispatch"]
  G --> H["DSQ"]
  H --> I["CPU runs the task"]
```

Each arrow is a handoff between the kernel and user space, which is where most of the engineering in this design goes.

## The user-space half

Qumun's Go package, `goland_core`, loads the BPF object, attaches the scheduler, and exposes the two ring buffers as a small API. Gthulhu's scheduler loop is built on it. Simplified, the loop looks like this:

```go
runtime.LockOSThread()
for {
	bpfModule.DrainQueuedTask()          // read runnable tasks from the queued ring buffer
	t := bpfModule.SelectQueuedTask()    // pick the next task by the policy
	if t == nil {
		bpfModule.BlockTilReadyForDequeue(ctx)
		continue
	}
	task := core.NewDispatchedTask(t)
	task.SliceNs = bpfModule.DetermineTimeSlice(t)
	_, task.Cpu = bpfModule.SelectCPU(t)
	bpfModule.DispatchTask(task)         // send the decision back through the user ring buffer
}
```

The default policy schedules by virtual runtime, gives latency-sensitive tasks an earlier deadline, and picks CPUs with topology in mind: the previous CPU when it is idle, then an idle SMT sibling or core, then a CPU sharing the L2 or L3 cache. Policies are plugins, so a different scheduling algorithm is a Go package rather than a new BPF program.

Gthulhu adds a Kubernetes layer on top. A Manager turns scheduling intent for workloads into per-node strategies, and a Decision Maker on each node resolves them to Linux threads. Each strategy carries a priority and a time slice and is keyed by thread ID, falling back to the thread group, because Linux schedules threads rather than processes. The scheduler loop consults these strategies when it picks a task and its time slice.

The hard part of the user-space half turned out to be the handoff rather than the policy. The loop runs on a locked OS thread, so the Go runtime cannot move it. Calls from Go into Qumun's C wrapper go through a narrow `runtime.asmcgocall` bridge instead of standard cgo, about 21 ns per call instead of about 220 ns in a microbenchmark, and the loop consumes the queued ring buffer itself instead of through another goroutine. Together with fixes to the dispatch handoff, this work took Gthulhu's score on the `schtest adaptive_priority` test from 9.66 to 0.19-0.22 against a pass threshold of 0.50, with `scx_rustland` scoring 0.16 in the same environment. Those runs used the C version of the BPF half; the [write-up](https://github.com/Gthulhu/docs/blob/main/docs/userspace-scheduler-optimization.md) has the details.

## The BPF half: why Go cannot simply compile to eBPF

An eBPF program written in C is compiled by clang to LLVM IR, and LLVM's BPF backend turns that into an ELF object. Besides instructions, the object carries BTF, the type information libbpf uses to relocate field accesses for the running kernel (CO-RE) and the verifier uses to check the program.

Go's standard compiler has its own backend and emits machine code without LLVM, so it has no way to reach the BPF backend. [TinyGo](https://tinygo.org) does: it is a Go compiler built on LLVM, its output can stop at LLVM IR, and because it was designed for microcontrollers, its runtime is small and can work without a garbage collector or goroutines.

TinyGo has no BPF target of its own. [tinybpf](https://github.com/kyleseneker/tinybpf), created by Kyle Seneker, fills that gap: it takes TinyGo's IR and rewrites it into IR that LLVM's BPF backend and the verifier accept.

```mermaid
flowchart LR
  A["main.go"] -->|TinyGo| B["LLVM IR"]
  B -->|tinybpf passes| C["BPF-ready IR"]
  C -->|"llvm-link, opt, llc"| D["main.bpf.o"]
  D -->|libbpf| E["kernel verifier"]
```

The passes remove the Go runtime calls BPF cannot run, place functions in program sections, turn bodyless `bpfKfunc...` declarations into kfunc externs with prototypes from kernel BTF, turn map variables into `.maps` definitions with BTF, and rewrite field accesses on `bpfCore...` structs into the intrinsics that make CO-RE work. Upstream tinybpf recently added `struct_ops` support, which is what makes a `sched_ext` scheduler possible. On top of it, our [fork](https://github.com/Gthulhu/tinybpf) added what Qumun needed: kfuncs declared from kernel BTF, `bpf.KsymExists`, sleepable `struct_ops`, typed maps with kptrs, `bpf.Callback`, kernel variables, and several CO-RE and BTF fixes.

## What the BPF half looks like in Go

A kernel struct is declared as a Go struct whose name starts with `bpfCore`. tinybpf names it `task_struct` in BTF and its fields `nr_cpus_allowed` and so on, so libbpf matches them against the running kernel:

```go
type bpfCoreTaskStruct struct {
	Pid               int32
	Tgid              int32
	Flags             uint32
	Comm              [taskCommLen]byte
	NrCpusAllowed     int32
	CpusPtr           unsafe.Pointer // const struct cpumask *
	MigrationDisabled uint16
	Scx               bpfCoreSchedExtEntity
}
```

A kfunc is a Go function declared without a body:

```go
func bpfKfuncScxBpfKickCpu(cpu int32, flags uint64)
func bpfKfuncBpfCpumaskTestCpu(cpu uint32, mask unsafe.Pointer) bool
```

The callbacks are ordinary Go functions. Here is the start of `select_cpu`:

```go
func goland_select_cpu(ctx unsafe.Pointer) int32 {
	args := (*selectCPUArgs)(ctx)
	p, prevCPU, wakeFlags := args.P, args.PrevCPU, args.WakeFlags
	thisCPU := int32(bpf.GetSmpProcessorID())
	thisAllowed := bpfKfuncBpfCpumaskTestCpu(uint32(thisCPU), p.CpusPtr)

	// Use a CPU the task can run on: prev_cpu, else the waker's, else the first allowed.
	if !bpfKfuncBpfCpumaskTestCpu(uint32(prevCPU), p.CpusPtr) {
		if thisAllowed {
			prevCPU = thisCPU
		} else {
			prevCPU = int32(bpfKfuncBpfCpumaskFirst(p.CpusPtr))
		}
	}
	// ...
}
```

The scheduler itself is a `sched_ext_ops` value whose fields are those functions, which libbpf attaches as a `struct_ops` map:

```go
var goland = bpfCoreSchedExtOps{
	SelectCpu: goland_select_cpu,
	Enqueue:   goland_enqueue,
	Dispatch:  goland_dispatch,
	// ...
}
```

`go tool tinybpf build .` produces `main.bpf.o`. It keeps the C object's map, program, and variable names and layouts, so Qumun's libbpf skeleton, its C wrapper, and the Go user-space half work with it unchanged. The 2,167 lines of `main.bpf.c` became 1,787 lines of Go in [`ebpf/main.go`](https://github.com/Gthulhu/qumun/blob/main/ebpf/main.go). Besides the policy-free user-space mode, the Go BPF half keeps Qumun's kernel mode, in which BPF schedules every task by deadline itself, as `scx_bpfland` does.

## Where Go and C disagree

The object compiled on the first attempt. Loading it took four more fixes, and none of them was a bug in the scheduling logic. Each came from a convention the C toolchain follows implicitly.

**Format strings must be writable.** The verifier first rejected `select_cpu`:

```
243: (85) call scx_bpf_error_bstr#140667
write into map forbidden, value_size=412 off=52 size=1
```

`scx_bpf_error_bstr` takes `char *fmt`, not `const char *`, so the verifier requires writable memory. TinyGo places string constants in the read-only `.rodata.str1.1`. scx's C `scx_bpf_error()` macro avoids this by declaring the format as `static char ___fmt[]`, which lands in `.data`. The Go version now keeps each format in a writable `.data.fmt` variable. The failing call sat on a bounds-check path that never runs in practice, but the verifier checks every path.

**Kernel enums need local enums.** The `exit` callback failed next:

```
failed to resolve CO-RE relocation <byte_off> [163] struct scx_exit_info.kind (0:0 @ offset 0)
```

In the kernel, `scx_exit_info.kind` is an `enum scx_exit_kind`, and libbpf matches an enum field only against a local enum of the same name. Go has no C enums, so the field was an `int32`. tinybpf now describes an integer type named after the enum, `type bpfCoreScxExitKind int32`, as that enum in BTF. We checked every relocation offline with `bpftool gen min_core_btf` against BTF built from scx's `vmlinux.h`: before the change, this was the one relocation of 101 without a match, and after it all of them match.

**Function types need a return type.** Built with LLVM 23, `llc` crashed in `DebugHandlerBase::beginFunction`. After bisecting the debug info on a CI runner, we found that TinyGo describes a function's type by its parameters alone, `!DISubroutineType(types: !{params...})`, while LLVM reads the first element as the return type. Every Go function's BTF `FUNC_PROTO` was off by one: `replaceCpumask(slot)` was described as `struct bpf_cpumask *(void)`. LLVM 22 emitted the wrong BTF without complaint; LLVM 23 read past the end of the list once optimization marked a function `DW_CC_nocall`. A new tinybpf pass adds each function's return type from its IR signature.

**Data layout must match what user space reads.** The scheduler then loaded and ran, but its statistics looked wrong. `nr_running` showed a value that looked like a timestamp, and the exit kind was `1635151433`, which is `0x61766E49`, ASCII `"Inva"`, the start of `"Invalid cpu: %d"`. Qumun's user space decodes `.bss` and `.data` from offset 0 with the C object's layout. TinyGo laid out variables in Go declaration order and dropped one counter that no BPF program used, which shifted every field after it, and the new format strings landed in front of the exit info in `.data`. Declaring the variables in the C object's order, keeping the unused counter, and moving the formats into their own section made all 21 `.bss` offsets match the C object exactly.

## Limits

Writing BPF in Go means writing in a narrow subset of Go. There is no heap allocation, no goroutines or interfaces, loops must be bounded, and the stack is 512 bytes, so the code reads more like C written with Go syntax than like ordinary Go. The build also needs TinyGo 0.44 and LLVM 22 or newer in addition to Clang, which the C wrapper and the monitoring BPF program still use.

We have not yet benchmarked the Go BPF half against the C one. The instruction streams differ, and the `adaptive_priority` numbers above come from the C version, so they should not be read as results for the Go build.

## Conclusion

With this change, Gthulhu's scheduler is Go from top to bottom: the scheduling policy and its Kubernetes integration in user space, and the `sched_ext` callbacks in BPF. One language and one toolchain now cover the whole scheduler, so `go vet`, `gofmt`, Go modules, and Go tests apply to the BPF half as well.

The lesson we take from the migration is that compiling Go to BPF is the easy part. Getting a Go scheduler loaded means meeting the verifier's memory rules, CO-RE's type-matching rules, LLVM's debug-info assumptions, and the data layout existing user space depends on, all of which C satisfies implicitly. Most of that knowledge now lives in tinybpf, so the next Go BPF program should not have to rediscover it. We hope this makes `sched_ext` and eBPF more approachable for Go developers, and we plan to offer our tinybpf changes upstream.

## About the Author

Ian Chen is an open-source developer focused on 5G and cloud-native architecture. He founded the Gthulhu project and is a major contributor to free5GC.

## Related links

- [Gthulhu](https://github.com/Gthulhu/Gthulhu) and its [documentation](https://gthulhu.org/)
- [Qumun](https://github.com/Gthulhu/qumun) and its [Go BPF scheduler](https://github.com/Gthulhu/qumun/blob/main/ebpf/main.go)
- [tinybpf](https://github.com/kyleseneker/tinybpf) and [Gthulhu's fork](https://github.com/Gthulhu/tinybpf)
- [Qumun: rewrite the BPF scheduler in Go (qumun#26)](https://github.com/Gthulhu/qumun/pull/26)
- [Gthulhu: build the Go BPF scheduler (Gthulhu#162)](https://github.com/Gthulhu/Gthulhu/pull/162)
- [`sched_ext` / scx](https://github.com/sched-ext/scx)
- [TinyGo](https://tinygo.org)
