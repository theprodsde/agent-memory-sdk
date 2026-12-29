# Contributing to Agent Memory

Thanks for considering a contribution! This project is young, issues get
answered quickly, and there is real, well-scoped work available.

## Good first issues

These are genuinely useful and don't require touching the decision engine:

- **Eval cases**: add adversarial cases to `benchmarks/datasets/` — queries
  that share words with a stored memory but mean something different. Every
  trap case that survives review makes the eval suite more credible.
- **Framework adapters**: a LangChain `BaseMemory` or LlamaIndex wrapper
  around `Memory.resolve()` / `Memory.remember()`.
- **External benchmark harness**: a runner that seeds LongMemEval or LoCoMo
  conversations and scores `resolve()` decisions against them.
- **Docs**: a worked example for a domain you know (support bot, coding
  agent, research assistant).

Open a [Discussion](https://github.com/TheProdSDE/agent-memory-sdk/discussions)
first for anything bigger than a file or two.

## Development setup

```bash
git clone https://github.com/TheProdSDE/agent-memory-sdk.git
cd agent-memory-sdk
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"           # base install
pip install -e ".[dev,semantic]"  # + vector search (sqlite-vec, fastembed)
pre-commit install
```

## Before you open a PR

All four must pass — CI enforces them (mypy is not advisory):

```bash
ruff check agent_memory/ mcp_server/ tests/
mypy agent_memory/ mcp_server/
python -m pytest tests/
agent-memory --data-dir /tmp/eval eval   # decision quality: 34/36, misses fail safe to VERIFY, never wrong REPLAY
```

Guidelines:

- **Decision quality over recall.** A change that makes more queries match
  is wrong if it lets a trap case replay the wrong answer. When in doubt,
  add the trap case to `benchmarks/datasets/decision_traps.json` first.
- **Both backends.** Retrieval changes need to pass with and without the
  `semantic` extra (`pip uninstall sqlite-vec fastembed` to test the
  lexical path).
- **No synthetic numbers.** Anything in docs/benchmarks.md must be
  reproducible by the commands shown next to it.
- Tests live next to the behavior they pin: `tests/test_decision_quality.py`
  for scoring, `tests/test_scale.py` for performance regressions,
  `tests/test_mcp_server.py` for the MCP reply contract.

## PR title and description (bot-checked)

A bot checks every PR's format and comments with exact, copy-paste fixes
if anything is missing. Editing the title/description or pushing a commit
re-runs the check and updates that same comment. Nothing is auto-closed
for formatting — fix the items and review proceeds. Caveat: the check
currently runs on the `pull_request` event (GitHub blocks
`pull_request_target` by default in public repos), so on fork PRs the
token is read-only and guidance lands in the job summary instead of a
comment; the check itself still passes/fails correctly. It is advisory
until the scoped `pull_request_target` policy is enabled — do not make
it a required branch-protection check in this form.

**Title:** `type(scope): short description (#issue)` — type is one of
`feat, fix, docs, test, refactor, chore, perf, build, ci`; scope optional.
Example: `fix(decision): NONE reason for non-empty store (#89)`

**Description:** fill in the template that appears when you open the PR —
what and why, linked issue (`Fixes #123`), type of change, test evidence
(exact commands + results), and the checklist. Source changes need tests;
user-visible changes need a `CHANGELOG.md` line under `[Unreleased]`
(or a one-line explanation in the description of why not).

**Self-check before opening** (30 seconds, saves a bot round-trip):

1. Title matches the format above and is 72 characters or fewer.
2. Every template section is filled — no leftover `<!-- comments -->`
   or `(commands + results here)` placeholders.
3. Linked issue number is present; one type box and every checklist
   box is ticked (`[x]`).
4. `git diff --stat origin/main` — if `agent_memory/` or `mcp_server/`
   changed, `tests/` changed too; `CHANGELOG.md` updated or explained.
5. Test evidence pasted from your terminal, not paraphrased.

**Review and merge rules:**

- CI must actually run and go green before anything merges to `main`.
  First-time fork PRs may sit at 0 check runs until a maintainer approves
  the workflow runs in the Actions tab — ping us if yours is stuck.
- Contributor PRs are merged with a merge commit so your authorship and
  contribution credit count properly, with a thank-you comment.
- Core-functionality fixes (decision engine correctness) are maintainer
  work; contributor-friendly work is labelled `good first issue` /
  `help wanted`. If you offer help on an issue, we assign it to you and
  review your PR with feedback rather than implementing it ourselves.
- Tests must look real and useful: realistic questions/data, meaningful
  assertions on the decision and its reason, failures reported honestly.
- No static word-list hacks or magic numbers: constants are named,
  documented with why, and configurable where sensible. Code follows
  clean-code / SOLID with why-comments and handled errors.

## Release process

Maintainers: push a `v*` tag; the release workflow builds, tests, publishes
to PyPI, and creates the GitHub Release. See the README's Release Process
section.
