# Why do agent usage records end up as a separate record standard rather than OpenTelemetry GenAI attributes?

**Short answer:** because several things a usage record needs for money —
attribution as required state, per-record identity with dedup and correction
semantics, an exact per-operation usage payload, and a merge model across
emitters — have no requirement-level home in the OpenTelemetry GenAI
conventions, and the conventions' own model pushes the mirror image:
**usage belongs in samples of a histogram metric, not in a per-event record
kept for billing**. The seams that exist (`gen_ai.*` attribute conventions for
provider/model and merge keys like the W3C trace id) are worth copying into
any record standard, but the billing-grade half will stay out of the telemetry
schema until a requirement-level home for it exists upstream.

A recurring practitioner question this week, around a new open standard for
recording agent usage — the [Agent Usage Detail Record (AUDR)
specification](https://github.com/openaudr/audr/blob/main/spec/SPEC.md) — asks
exactly this: why not put the usage records themselves into OpenTelemetry, now
that the GenAI semantic conventions have spans and metrics for model calls?
The short answer is that the two formats describe different things: one is
sampled and aggregated for diagnostics; the other has to arrive once, per
metered operation, with the attribution fields that make the row billable.

## Where OpenTelemetry reaches, and where it stops

The current GenAI conventions cover the diagnostic path well:

- Spans such as the client and server generation spans exist with attributes
  like `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`,
  `gen_ai.response.model`, token counts, finish reasons, and a growing set of
  operation-specific attributes. Core identifier attributes such as
  `gen_ai.operation.name` and `gen_ai.provider.name` are Required but still
  at Development stability, as are the usage-adjacent span attributes; that
  level rather than Stable means the register can still reshape them, though
  it does not block emitting them today.
- The `gen_ai.client.token.usage` metric definition explicitly says it is for
  a histogram of token usage with `gen_ai.token.type` as a required
  dimension — deliberately expressed as a metric, not as a per-run record.
- Requirement levels exist for a reason: span attributes come with levels
  like Required, Conditionally Required, Recommended, and Opt-In, and
  anything below Required can legitimately be missing from an emitted span.

None of this includes the fields that make a usage record *billable*:

- There is no required `account`, `subscription`, `feature`, `environment`,
  or cost-attribution dimension in the GenAI conventions, and a
  billing-critical field cannot live in a span attribute chain that has no
  Required level for it — the collector or application would need its own
  convention to guarantee presence. The semantic-conventions naming guidance
  is explicit: application-specific attributes are recommended to be prefixed
  with a reverse domain name, meaning they become a private convention
  layered on top of the standard, not the standard.
- There is no dedup or correction record type: spans carry no field for "this
  span replaces an earlier one." A billing pipeline built on spans would need
  to define its own retry, merge, and correction rules outside the spec.
- There is no merge key across emitters. The GenAI span tree relies on
  parent-child relationships of spans inside a trace; nothing in the
  conventions guarantees that "the harness's span" and "the router's span"
  for the same metered operation share a key a billing pipeline can group on
  without each instrumentation agreeing to a custom attribute.

The GenAI attribute namespace conventions also do not allow arbitrary
first-party attributes in their reserved `gen_ai.` namespace for billing
fields; adding, say, a required `gen_ai.account.id` is a change to the
register itself, going through the conventions' requirement-level and
compatibility machinery — which is exactly the kind of work a separate
specification avoids by owning its schema.

## Where usage records and spans actually meet

The seams are real but narrow. A usage-record format can carry, as one
optional field, the W3C trace id of the underlying instrumented call; the
AUDR specification does exactly this with its `run.trace_id` attribute, so a
record can land next to the trace that billable operation actually produced
without the trace ever holding billing dimensions. Conversely, a collector
receiving spans plus records can join the two streams for dashboards without
either format defining the other.

This is also the shape the OpenAI Agents SDK tracing-processor adapter in the
upstream repository proposes: emit a record per span alongside, not instead
of, the SDK's default exporter — a tracing-processor interface that receives
every agent, generation, function-tool, and handoff span, and maps the trace
id and span ids into the record's `run.run_id` and `run.span_id` fields. That
is the honest shape of interoperability between the two systems today:
reference-correlation, not field unification.

## How to verify this on a live pipeline

- Read the GenAI span and metric convention tables and check the requirement
  levels: notice which attributes are Required, which are
  Conditionally-Required "if available," and which are Recommended, meaning
  emissible but never guaranteed present. Any attribute you cannot guarantee
  present is not an attribution key you can bill on.
- Query the OpenTelemetry schema registry (or the generated docs in the
  dedicated repo) for `account`, `subscription`, `environment`, or correction
  fields under the `gen_ai` namespace: they are not there today.
- In your own pipeline, emit a generation span and try to express "this is a
  corrected re-statement of that earlier operation" — there is no
  span-level mechanism for it; corrections are a record-side operation, which
  is why a record carry-forth field like an id that supersedes an earlier
  record id is a different shape than telemetry re-emit.
- Contrast the number of usage records your harness, gateway, and SDKs
  produce against the number of billing rows you actually need; the record
  format's dedup key is documented in its spec, whereas the span equivalent
  would be a custom attribute, not a spec field.

## Limitation

This is a snapshot of two evolving artifacts: the OpenTelemetry GenAI
conventions are still working through stability promotions and could add a
billing-adjacent attribute or an explicit usage-event signal in a future
version, at which point the boundary moves; and AUDR itself is at 1.x with
its own correction and dedup semantics evolving. Keep the decision pinned to
the requirement levels and merge/correction semantics you can verify in the
current documents, not to a fixed conclusion that never re-checks.

## References

- [Agent Usage Detail Record (AUDR) technical specification v1.1.0](https://github.com/openaudr/audr/blob/main/spec/SPEC.md)
- [OpenTelemetry GenAI semantic conventions, dedicated repository](https://github.com/open-telemetry/semantic-conventions-genai)
- [GenAI spans specification](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)
- [GenAI metrics, `gen_ai.client.token.usage` histogram (semantic-conventions v1.38.0)](https://github.com/open-telemetry/semantic-conventions/blob/v1.38.0/docs/gen-ai/gen-ai-metrics.md)
- [Semantic-conventions attribute requirement levels](https://opentelemetry.io/docs/specs/semconv/general/attribute-requirement-level/)
- [Semantic-conventions attribute naming guidance (application-developer prefixes, reserved namespaces)](https://github.com/open-telemetry/semantic-conventions/blob/main/docs/general/naming.md)
- [Adapter issue: OpenAI Agents SDK tracing processor emitting AUDR records](https://github.com/openaudr/audr/issues/101)

## Community discussion today

Coverage for this run: the two archive-opted Slack workspaces, three
allowlisted channels in total, were read through the approved read-only
archive; the 24-hour window held no message in any approved channel, and the
7-day window held one earlier slack message whose follow-up lead — that
whether the attribution requirement could be met inside OpenTelemetry's
event model or instead needs its own record standard is exactly the question
worth answering against the primary specs — is carried by this page across
both days. The two allowlisted Discord workspaces, ten channels, remain
inaccessible this run because the visible web client has no active session,
so their activity is a coverage gap, not a claim of quiet. The public r/eBPF
page was reachable this run, but had no substantive unanswered technical
question in the window that fits the daily slot. The bpf mailing-list
archive was read as an ordinary public web page and was quiet in this
window; the public OpenTelemetry GenAI and AUDR spec pages were read as the
question's primary sources.

**One substantive exchange continued from yesterday's question.** The
follow-up in the archived thread pressed the point that the attribution part
of a usage record is not exotic — an event payload with a required
attribute-set definition, in OpenTelemetry terms, already expresses it — and
asked what remains that a separate record standard is genuinely needed for.
Working from the primary documents: events defined in the GenAI conventions
still resolve back to attribute requirement levels rather than to a
per-record identity with correction semantics, and the specific pieces that
have no convention counterpart today are the billable-record envelope
itself — an emission-level idempotency key for each emitted row, a merge key
that groups the same billed operation across components, and correction
replacement — while the naming guidance explicitly routes company-specific
fields to reverse-domain prefixes, which makes them private conventions on
top of the standard rather than portable ones. That follow-up call is
exactly the boundary this page documents above, and it remains an open
conversation in the source communities rather than a settled specification
choice.

**Quiet or unavailable elsewhere.** The archived Slack channels held no
24-hour-window message; that part of the window is a coverage gap, not
silence. The two Discord workspaces could not be read. No named question of
the day came from Reddit or the mailing list this run. Where the coverage
gap names no activity, read it as a gap, not absence.
