# Dependency updates (Renovate)

[Renovate](https://docs.renovatebot.com/) looks for new versions and proposes them as pull requests. Settings:
`.github/renovate.json5`. Nothing is merged automatically. **A merge into `main` deploys to production**, as always.

## What is tracked

| Where | What |
|---|---|
| `pyproject.toml`, `uv.lock` | the direct packages, including the `dev` and `hooks` groups and the `e5` extra; the supported Python (`requires-python`) |
| `Dockerfile` | the Python and uv images |
| `docker-compose.yml` | PostgreSQL |
| `.github/workflows/` | actions and the runner's Ubuntu version |
| `scripts/secrets.sh` | the Gitleaks image and its digest |

Each version is written once. What must agree reads it from there, or changes in the same pull request:

| Version | Written in | Used by |
|---|---|---|
| Python | `Dockerfile` (stage `base`) and `requires-python` | one pull request changes both (group "Python"). A build fails when they differ |
| PostgreSQL | `docker-compose.yml` | `scripts/test-offline.sh` reads it, on your computer and in CI. **Production has its own copy, see below** |
| Gitleaks | `scripts/secrets.sh` | the pre-commit hook, `make secrets` and CI, which all run this script |

**Indirect packages** get no routine pull requests of their own: they move when a direct package needs it, by
`make lock ARGS="--upgrade-package <name>"`, or by a security fix. The 7-day age is checked for the proposed package, not for
indirect ones that come with it. `torch` has no version in `pyproject.toml`, so it is one of these.
**Python patch releases** (3.15.x) need no pull request: the image tag `3.15-slim` follows them, and CI builds with
`--pull`.

## What happens when

| Update | How it arrives |
|---|---|
| Patch and minor | on Mondays (Europe/Berlin), when the release is at least 7 days old and CI passed on its branch |
| Major, any package | listed under "Pending Approval" in the Dependency Dashboard; tick it to start |
| Python minor (3.15 to 3.16) | the same, by approval; no 7 days, since its image tags are pushed again every few days |
| PostgreSQL major (17 to 18) | the same, by approval, **and needs a database migration** (below) |
| Security fix | at once, any day, also a major one: no approval, no 7 days, no limit, and the pull request does not wait for CI |

At most three update branches are open at a time; security fixes do not count. Related packages come together: LangChain
ecosystem (with LangGraph, LangSmith and `openai`), web framework and sign-in, PostgreSQL driver, image processing,
development tools. Major updates of a group are a separate pull request.

The **Dependency Dashboard** is a GitHub issue that Renovate keeps up to date with every update it knows of, including
those that wait.

- **A branch whose CI fails gets no pull request**, also after an approval. It stays under "Pending Status Checks" on the
  dashboard and takes one of the three places. Look there when Mondays become quiet: open the branch's run under
  Actions, then fix the cause or delete the branch.
- Pull requests are opened on Mondays only. A branch that turns green later waits for the next Monday; tick its box on
  the dashboard to get it sooner.

## CI

`deploy.yml` runs for every push to `renovate/**`: secret scan, build, lint, all offline tests with a throwaway
PostgreSQL, and the start of the app. The pull request opened afterwards has the same commit, so its own run is skipped:
the results of the push are shown on it. A skipped job counts as passed on GitHub, so look at the checks marked
"(push)". Renovate keeps a branch on the current `main` (`rebaseWhen`), because CI tests the branch and not a merge
result. A newer push cancels the older run of the same branch.

Publishing and deploying are unchanged: only on `main` of the production repository. A Renovate branch cannot do either.

## PostgreSQL major versions

A new major version cannot read the old data files. Green CI says nothing about this: it always starts with an empty
database. Production does not follow this repository either: its version is `banknote_app_db_image` in the infrastructure
repository (`ansible/roles/banknote_app/defaults/main.yml`), which Renovate does not see here.

- **Minor (19.0 to 19.1):** merge here, then set the same version in the infrastructure repository.
- **Major:** production first, with the migration in the infrastructure repository (`docs/banknote-app.md`, "PostgreSQL
  major upgrades"). Then here: the image and a new volume named after the version in `docker-compose.yml` (now
  `db-data-19`; a test compares the two), and the local data as below.

**Local data.** With a new volume the app starts with an empty database. To keep the old one, copy it before the first
`make start`. From 17 to 19, in Git Bash:

```sh
docker compose stop web                 # with the old docker-compose.yml: nothing writes any more
docker compose exec -T db pg_dump -U banknote -d banknote --no-owner > ../banknote-17.sql
docker compose down                     # keeps the volumes
# now take the new docker-compose.yml (git pull, or switch the branch)
docker compose up -d --wait db
docker compose exec -T db psql -U banknote -d banknote -q -v ON_ERROR_STOP=1 --single-transaction < ../banknote-17.sql
make start
```

The dump holds personal data (chats, photos, e-mail addresses): keep it outside the repository and delete it afterwards.
The old volume (`banknoteai_db-data`) stays as it was; remove it with `docker volume rm` once nothing is missing.

## Set up GitHub (once)

1. Merge the branch with `.github/renovate.json5` into `main` first: Renovate reads its settings from the default branch
   only. If the app is installed earlier, it proposes a configuration of its own; close that pull request.
2. Install the [Renovate app](https://github.com/apps/renovate) for **this repository only** ("Only select
   repositories") and accept its permissions. They include writing code, pull requests, issues and workflow files; it needs
   no secret of ours.
3. Settings → General → Features: **Issues** must be on, for the dashboard.
4. Settings → Advanced Security: turn on **Dependency graph** and **Dependabot alerts**. Leave "Dependabot security updates"
   and "Dependabot version updates" off, or both tools open pull requests. Without the alerts, Renovate still uses the
   public OSV database.
5. Recommended: Settings → Environments → `production`: keep its deployment branch rule at `main`.

GitHub Free has no branch protection for private repositories, so nothing stops a merge with failed checks. Merge only
after CI has passed, also a security fix, whose pull request opens before its checks are done.

## Change the configuration

```sh
make renovate-check       # the official validator, strict, in Docker (downloads the Renovate image)
```

Three rules are there for reasons that are easy to miss:

- **All of Monday** is open, not only the early hours: a pull request is opened by a later run than its branch, after
  CI, and never outside the schedule.
- **uv is looked up on PyPI**: `ghcr.io` gives no release dates, so its updates would never become 7 days old.
- **`requires-python` uses `pep440` versioning**: the default would turn `==3.13.*` into one exact release.
