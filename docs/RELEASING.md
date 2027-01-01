# Releasing

## Pre-release Checklist

1. Run quality checks:
   - `ruff check .`
   - `mypy src tests scripts`
   - `pytest -q`
2. Update `CHANGELOG.md` with release notes.
3. Verify README commands against current CLI options.
4. Ensure benchmark scripts still run on at least one smoke configuration.

## Verify the candidate revision

Follow the [recorded reward comparison checks](reward-replay-candidate.md)
to verify the pinned trajectories in the checkout and the installed command
outside it. Keep the revision, wheel digest and results together.

[Full CI](../.github/workflows/ci.yml) runs by manual dispatch. Check the run's
commit against the proposed revision and review the
[expected jobs](../CONTRIBUTING.md#required-checks-before-pr). If a matching run
is missing, record CI as unverified until an authorized manual run covers that
commit. [Pages](../.github/workflows/pages.yml) can deploy documentation on a
push to `master` independently of CI.

Check required review and approval separately. [#491](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/491)
records a historical approval gap despite green checks. Tagging, publication
and deployment each need their existing authorization.

## Suggested Tag Format

- `vMAJOR.MINOR.PATCH`
- Example: `v0.2.0`

## Release Notes

Release notes should emphasize:

- circadian algorithm changes
- benchmark protocol changes
- reproducibility or tooling changes
