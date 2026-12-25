# eunomia-qa runner

Repository-owned QA automation consists of the task prompt, archive reader,
and publication validator in this directory. Workspace scheduling and agent
selection are external to the repository. The active agent owns the
publication end to end and may use `verify_publication.py` for deterministic
privacy, content, build, render, scoped-commit, push, and live-page checks.

No repository launcher, model allowlist, fixed model role, mandatory local
model, or preflight choreography is required. Do not reintroduce those through
a wrapper or hidden helper.

## Publication policy

Coverage, freshness, and archive-access gaps never stop a run: the prompt and
the `eunomia-community-radar` skill instruct the agent to continue with
existing readable archive data, past real unresolved questions, permitted
public community pages, and public primary documentation, and to report the
gaps honestly inside the page and the run report. A retry continues the same
candidate: the four files for the date are finished and improved, never
duplicated or discarded. The run still fails truthfully on real validation
failures — anonymization/privacy checks, content tests, build, render,
commit/push, remote-containment, or public-page checks — never silently.

## Usage

Resolve the placeholders in `prompt.md` with a private snapshot path, private
receipt path, the current date, and exactly one invocation of
`archive_reader.py snapshot`. Then give the resolved prompt to the active
Workspace agent.

## Required environment (mounted, unchanged)

| Variable | Purpose |
|---|---|
| `EUNOMIA_QA_ARCHIVE_DSN` | PostgreSQL DSN for the Slack archive (read-only role) |
| `EUNOMIA_QA_STATE_DIR` | (optional) state dir; default `/workspaces/.agent-state/eunomia-qa` |

## Host prerequisites (validator Chromium render)

The `render` check runs the validator's bundled Chromium headless shell against the
static export. A freshly provisioned Debian/Ubuntu host is missing the shared
libraries that shell links against, so `render` fails until they are installed:

```bash
sudo apt-get install -y \
  libnspr4 libnss3 libatk1.0-0 libatk-bridge2.0-0 libdbus-1-3 \
  libatspi2.0-0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 \
  libgbm1 libxkbcommon0 libx11-6 libxcb1 libpango-1.0-0 libcairo2 libasound2
```

This is only exercised on the full-publish path (a new candidate commit); the
`skipped_already_published` re-verify branch does not run `render`, so the receipt
can still close out without it. Reinstall after a host rebuild before running a
fresh candidate's validator.

## Flow

1. The active agent reads the resolved prompt and routed radar skill.
2. It runs the injected snapshot command once and uses whatever permitted
   coverage is available.
3. It resumes an unpublished candidate before creating a new one, regardless
   of calendar rollover.
4. It repairs and validates the content, then runs `verify_publication.py`
   with the candidate date.
5. The validator commits only the candidate pair and indexes, preserves other
   worktree/index state, pushes, and verifies both articles and both indexes.
   When the candidate is already committed and contained in remote main, it
   skips the commit/push and re-verifies the live pages instead of failing on
   the published state.
6. Any failure is reported as incomplete and repaired in the same work chain;
   only a successful live verification is publication success.

## Known race recoveries (observed 2026-12-24)

- If the push is rejected as non-fast-forward, another agent pushed meanwhile.
  A plain `git rebase` fails in the shared checkout because other agents keep
  unrelated staged files. Replay only the validator's commit onto the fetched
  `origin/main` with plumbing on a temporary `GIT_INDEX_FILE` (`read-tree
  origin/main`, `update-index` the four owned paths from the old commit,
  `commit-tree`, `update-ref`), push, then rerun the same validator command;
  it skips the finished checks and closes the receipt on the live pages.
- The 20-minute public check can expire while the Pages deploy for the pushed
  tip is still queued (deploys here have taken 30-50 minutes). When the receipt
  says `public check failed ... HTTP 404` and `gh run list` shows the run for
  the pushed SHA still in progress, watch that run to success and rerun the
  same validator command once; do not treat the 404 as a content failure.

## Security invariants

- All intermediate files live in the private temporary directory (0700);
  the runner forces the report/events files to 0600.
- `archive_reader.py` enforces read-only transactions, rejects privileged
  roles, rejects any write grant, bounds the snapshot to 120 KB (truncating at
  a line boundary with the most recent messages kept when the window is
  larger), and bounds stdout to counts/reason codes (never raw message text,
  identities, the DSN, SQL, or exception details).
- The raw snapshot lives only in the private workdir and is removed when the
  run exits; transcripts, logs, prompts, sessions, and raw snapshot text are
  never stored in Git or persistent state.
- The receipt is written only by `verify_publication.py`, never by the agent
  or the entry.
- Private receipt and validation artifacts are mode `0600` when written by the
  validator. Workspace-owned retention is outside this repository's contract.
