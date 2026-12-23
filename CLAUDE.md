# Repository standards

Apply these instructions only to this repository. Reuse existing tools and workflows
where they meet the requirements. Add missing checks with tools suited to the stack.

## Standard Make commands

Maintain a Makefile at the repository root. Declare command targets as `.PHONY`
and reuse existing project scripts. Document each command in the README.

- `make start` starts the local application and required services.
- `make stop` stops them while preserving local data and volumes.
- `make restart` stops and starts them in order, applying configuration changes.
- `make test` runs the automated unit and integration tests.
- `make review` runs all code quality and security checks listed below, without
  modifying files or rerunning the test suite.

For projects without a local runtime, omit the three lifecycle commands.
Return a nonzero exit code when a required check or test fails.

## Automated checks

- Configure linting, static analysis and type checking where supported.
- Check for duplicated code, dead code and excessive complexity.
- Use Gitleaks for secret scanning. Audit dependencies for known vulnerabilities.
- Maintain unit and integration tests. Add a regression test for each bug fix.
- Share check commands and configuration between local development and CI.

## Pre-commit hooks

- Add version-controlled pre-commit hooks. Provide `make hooks` to install them.
- Run linting and Gitleaks on staged changes before every commit.
- Keep full test suites, slow analysis and network-dependent checks in CI.

## GitHub Actions

- Run Gitleaks on the full Git history with redacted output. Fetch the full
  history for this job and block publication and deployment on failure.
- Run all applicable checks on pull requests and pushes to the default branch.
- Fail CI on lint, type, test or secret-detection failures. Document which other
  findings block CI and surface advisory results in the workflow summary.
- Minimize pipeline time without reducing coverage. Avoid duplicate runs, cancel
  superseded PR checks and parallelize independent jobs where it saves time.
- Cache dependencies and Docker layers using relevant lockfiles and build inputs.
  Reuse build outputs across jobs when practical. Keep deployment jobs safe from
  cancellation and preserve existing release conditions.

## Dependency updates

- Use Renovate for all supported dependencies, Docker images and GitHub Actions.
  Keep its configuration in the repository and validate it after each change.
- Group related dependencies. Schedule regular updates weekly.
- Prioritize security fixes: open them immediately, outside the regular schedule.
- Require manual approval before starting regular major upgrades.
- Merge only after CI passes, security fixes included. Disable automerge.

## Python projects

- Use uv for dependency management. Maintain pyproject.toml and commit uv.lock.
- Use Docker for reproducible development and CI. Install from the same lockfile
  in both environments with uv sync --locked. Verify the image builds and runs.

## Documentation

- Update affected documentation in the same change as the code or configuration.
- Keep setup, hook installation, checks, tests and CI instructions accurate.
- Verify documented commands and examples whenever they change.
