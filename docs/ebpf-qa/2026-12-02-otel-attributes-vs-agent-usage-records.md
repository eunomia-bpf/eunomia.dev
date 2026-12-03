# Can OpenTelemetry carry the attributions an agent usage record needs, and where does the answer really stop?

**Short answer:** for the common case, yes — the required attribution can be
carried today on a log record whose time is the operation completion time and
whose resource attributes identify the model and provider, provided the usage
counters are published under a recorded allowance (which happens through the
code-based allows process in the OpenTelemetry semantic-conventions
repositories, or, until then, under an application-defined attribute
namespace). For "billing-grade" fields that the GenAI conventions do not
define and that have no counterpart elsewhere — the full usage block, an
account dimension, feature identifiers, and the correction record that fully
restates an earlier one — a separate usage-record standard remains the cleaner
home, and the two connect through `trace_id`/`span_id` rather than through the
telemetry pipeline.

This week a new open standard for agent usage records
[AUDR](https://openaudr.dev/) has been circulating, and the recurring
practitioner question around it is the one above: does OpenTelemetry's
existing GenAI work already solve the attribution problems such a standard
addresses, or does it genuinely stop at observability? The decisive boundary
is not spans versus records; it is which requirements each signal model can
carry without contravening the semantic-convention guidelines or falling out
of an allowlist.

## What the conventions actually cover today

The [GenAI semantic
conventions](https://github.com/open-telemetry/semantic-conventions-genai)
define spans, events, and metrics for model calls, agents, and tool
execution. The telemetry side is genuinely well covered: a generation span
can carry operation name, provider, request and response model, token
counts, and finish reasons; there are recommended client and server metrics;
and the per-model-call path is now being stabilized release by release in the
separate dedicated repository.

But attribution, meaning "which account, subscription, or feature this one
operation bills against," is exactly the kind of dimension the conventions
have deliberately kept out of their controlled attribute namespaces. An
application is allowed to attach custom attributes to any telemetry item, but
stable, cross-vendor meaning for them cannot be invented client-side: per the
semantic-convention guidelines, client-defined custom layers can register
their own namespace but are supported only in Beta and can collide. The
workable present-day options are:

- carry these dimensions as resource attributes or span attributes from a
  namespaced prefix that no first-party vendor will later redefine (the
  guidelines reserve non-standard prefixes for exactly this);
- wait for or propose the attribute in the GenAI conventions through an
  addition, which requires filled-out stability, examples, and requirement
  levels, so any new generation of GenAI telemetry attributes is sampling-safe
  and collision-free;
- transport the attribution entirely outside telemetry, keyed only by the W3C
  trace and span identity so that the billing system can join later.

Each choice is safe today; the first one is what most gateway products do in
practice, and the second is the only path that can make the field stable
everywhere.

## Data versus decisions: corrections, retries, idempotency

The second boundary is the harder one, and it is about the durability rules
the record format enforces, which an observability pipeline treats very
differently. An observability record is a sample: losing one makes the trace
sketchier but nothing downstream is wrong. A billing record is an assertion:
if two emitters independently describe the same operation, the billing system
must assemble both observations, deduplicate retries, and apply one final
state with provable yet auditable correctness. The usage-record spec handles
this exactly: the
[spec](https://github.com/openaudr/audr/blob/main/spec/SPEC.md) defines a
merge key of run and span identity under which records from different
emitters describing the same operation are merged, each record carries its
own idempotency key, a correction fully restates an earlier record from the
same component, and a missing environment makes the record uneatable in any
rating pipeline.

An observability pipeline can implement its own data-handling policies of the
same shape — deduplication, retry, event-timestamped completion, and
attribution — but nothing about the OTLP transport requires it, and hooks like
`span.status`, `error.type`, and event timestamps answer a different question
("what happened to this operation") instead of the question of who concluded
the billing dimension was needed and in which deployment environment. Those
rules are not less real for being backend rules; they are precisely why you
would want records with this signature to keep a spec of their own. The
GenAI conventions define a stability lifecycle for what is a convention; the
usage-record spec defines a stability for what a billable claim is. Keeping
the two separate lets each advance independently, but it leaves the
connective tissue — an event's `run.outcome`, `error_code` on the run, or
final cost — to agree across both sides of a sink.

## A boundary the two communities agree on

Notably, both sides agree on the core principle. The GenAI conventions
already include `gen_ai.*` token and duration metrics, and the
specification-repository guidance for billing-adjacent data has consistently
encouraged moving the exact duplicate information of event-specific usage out
of spans and into metrics when the counts are needed at scale in a time series
rather than as per-event annotations. A usage record is a per-operation event
and was never the shape a histogram is meant to take, so recomputing usage
from convention metrics is the standard's territory, not the telemetry
pipeline's. Conversely, a usage-record standard gets the transport for free
and, by attaching `run.trace_id` to each record, it can land next to the same
trace without the trace keeping billing dimensions inside the telemetry —
keeping redacted content tokens, sampling, and metadata fields out of the
sample population.

## How to verify this on a live pipeline

- Run an instrumentation that already emits the current GenAI conventions,
  and enable the `OTEL_SEMCONV_STABILITY_OPT_IN` opt-in that the descriptions
  of the transition added to the conventions describe for the transition
  period between the older and newer attribute sets.
- Check on a real generation span, and one `invoke_agent` span, that the
  operation name, request and response model attributes exist and are
  populated; attach your custom attribution attributes only with the
  reserved non-conflicting namespace and confirm they survive a
  collector pipeline.
- Look at the collector output record count: if you stream a generation event
  per operation and instrument both client and server sides, you will get a
  token-usage histogram plus a duration histogram; then note what the
  required connective tissue would be to reconstruct a per-operation payable
  record — you would need the run and span identity, a stable sampling
  guarantee of never dropping an event, and a merge-and-correct rule. None of
  these are attributes; they are pipeline invariants.
- On the usage side, feed a probe event with missing `environment` through
  the pipeline, and verify the sink rejects (or, per the spec, ignores) it.
  Then apply a correction record with a fresh id and the same emitter, and
  confirm the billing view shows only the corrected state, because the sink
  replaced per the spec's deduplication and correction rules.

That live check shows the seam exactly: telemetry carries a trace and metrics
from the same calls, while the per-record billing pipeline carries the
attribution, idempotency, and correction semantics.

## Limitation

The GenAI conventions are still at the Development stability level; any
attribute-level decision made today has to expect the register to reshape it
before Stable. Conversely, a usage-record standard is frozen only by its own
version (the schema is versioned with major-version rejection and closed
objects), so the seam you depend on — `trace_id` correlation and your
specific custom attribute names — is a compatibility decision you maintain
across two independently versioned artifacts, not a single unified schema.
The honest engineering rule: route observability through OpenTelemetry, keep
billing-grade attribution records in a record format that specifies merge,
dedup, and correction semantics, and connect them with W3C trace and span
identifiers rather than duplicating attribution into telemetry attributes.

## References

- [OpenTelemetry GenAI semantic conventions, dedicated repository](https://github.com/open-telemetry/semantic-conventions-genai)
- [GenAI spans specification](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)
- [GenAI metrics (v1.38.0)](https://github.com/open-telemetry/semantic-conventions/blob/v1.38.0/docs/gen-ai/gen-ai-metrics.md)
- [OpenTelemetry semantic-convention groups and attribute naming guidance](https://opentelemetry.io/docs/specs/semconv/general/naming/)
- [Agent Usage Detail Record specification v1.1.0](https://github.com/openaudr/audr/blob/main/spec/SPEC.md)
- [AUDR project site](https://openaudr.dev/)
- [OpenInference donation into OpenTelemetry (background on instrumentation ownership)](https://github.com/open-telemetry/donation-openinference)

## Community discussion today

Coverage for this run: the two archive-opted Slack workspaces, three
allowlisted channels in total, were read through the approved read-only
archive and held no message in the 24-hour window; the 7-day window held one
slack message, which supplied the lead for today's question. The two
allowlisted Discord workspaces, ten channels, remain inaccessible: the web
client sits at its sign-in screen with no active session, so their activity
is a coverage gap, not silence. The public r/eBPF page was not reachable this
run, which is a second coverage gap, not a claim of quiet. The public bpf
mailing-list archive was read as an ordinary web page through its plain
listing and was busy; it was not the source of today's question, but its
themes are summarized below.

**Subprogram sharing gained a follow-up and a load-speedup proposal.** The
v2 series sharing subprograms between programs continued from the week's
earlier version, and a separate three-patch follow-up appeared that limits
the re-verification of shared entries to the functions they actually call
and checks each global function once instead of per entry. The boundary for
practitioners is unchanged from last week: load-time sharing becomes
relevant with large schedulers or big dataplanes, and the re-check order
between caller and callee verification decisions is what the reviewed series
tries to make cheaper. References: the shared subprogram and load check
series on the public list.

**Per-task recursion tracking moved from RFC to tracked follow-ups.** The
v3 series checking recursion per task for preemptible programs now has an
explicit follow-up series for struct_ops and PREEMPT_RT. The operational
consequence is the same one discussed when the original series appeared:
whether a re-entrant same-task invocations budget is charged globally or per
task determines whether an agent-like burst of tool calls that re-enter a
BPF hook is treated as recursion or as independent work.

**Arena work widened: external page import and an atomics port.** A v3
series lets a BPF arena import external kernel pages, and LoongArch adds
support for arena atomics; a related small fix drops the write-active count
when a writable arena mapping closes. The combined takeaway for anyone
using arenas as shared scratch space is that arena memory is being pushed
toward observable kernel-owned pages with real memory-ordering support,
while the write-active bookkeeping still has lifecycle edges that needed
correction.

**HID and uaccess get hardening on the failure paths.** A pair of HID fixes
targets the device event buffer, and a v2 series makes user-access helpers
refuse and warn when the caller has no address space
(`current->mm == NULL`), closing off a class of kernel faults where a BPF
helper runs in a context that cannot validly access user memory at all.
This generalizes the same rule that has recurred at the BPF/kernel
boundary: the context that makes a user pointer valid is a property of the
calling context, and helpers that assume it need to check, not assume.

**A question about tooling around BPF object formats.** One non-patch
thread asked for help building an alternative tool around BPF's use of ELF
— the loader file format. It matters to practitioners because every BPF
artifact today travels as an ELF object with BTF, and a tool that wants to
read, transform, or regenerate those objects has to get the ELF and
relocation handling right; the existing `bpftool` and `libbpf` operate as
the de facto reference implementations for this format.

**Quiet or inaccessible elsewhere.** The archived Slack channels had no
24-hour-window discussion aside from the single 7-day message behind today's
question; the Discord workspaces could not be read; r/eBPF was unreachable
this run. Where the coverage gap names no activity, read it as a gap, not
silence.
