<!--
Thanks for contributing! Please fill in every section below.
A bot checks the format and will comment with exact fixes if anything
is missing — editing this description re-runs the check automatically.
First time here? That's fine: guidance on your PR is part of the deal.
-->

## What and why

<!-- What does this change, and why? 2-5 sentences. Replace this comment. -->

## Linked issue

<!-- e.g. Fixes #123  (or "Refs #123" if it does not fully close it) -->

Fixes #

## Type of change

<!-- Tick one (replace [ ] with [x]): -->

- [ ] Bug fix
- [ ] New feature
- [ ] Tests / benchmark scenario
- [ ] Documentation
- [ ] Refactor / chore (no behaviour change)

## Test evidence

<!-- Paste the exact commands you ran and their results, e.g.
     python -m pytest tests/test_decision_quality.py -q
     12 passed in 4.52s
     If you could not run tests, say why here instead. -->

```text
(commands + results here)
```

## Checklist

<!-- Tick each item, or leave it unticked and add "n/a — reason" on the
     same line (e.g. docs-only PRs). Never tick falsely: the bot checks
     ticks against the diff. -->

- [ ] Tests added/updated (or mark n/a with reason), and they look real
      and useful — realistic questions/data, meaningful assertions on
      the decision and its reason, failures reported honestly (not
      generic filler)
- [ ] `CHANGELOG.md` updated under `[Unreleased]` (or mark n/a with
      reason, e.g. docs-only)
- [ ] Docs updated if behaviour or usage changed (or not applicable)
- [ ] No static word-list hacks or magic numbers — constants are named,
      documented with why, and injected/configurable where sensible
- [ ] Code follows clean-code / SOLID: small functions, why-comments,
      errors handled, failures quarantined not silently swallowed
- [ ] I understand CI must actually run and go green before merge;
      first-time fork PRs may need a maintainer to approve workflow runs
