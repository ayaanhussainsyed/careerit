"""GitHub — the strongest evidence any source can produce.

A commit is immutable, timestamped, attributed, and resolvable by anyone with
the URL. That is the definition of Tier A, and it is why a repository can ground
a résumé claim in a way a document never can.

This is the light form of the plan's "Pass A": deterministic facts, no model.
Everything here is read from GitHub's own API and recorded as a measurement —
commit counts, contributor shares, language byte counts. Nothing is estimated,
because the attribution gate downstream will refuse any figure that does not
trace back to one of these values, and an estimate dressed as a measurement is
precisely the failure this system exists to prevent.

Two API choices worth explaining:

  contributors, not commits   `/contributors` returns each person's commit count
                              in ONE request, giving both the contributor count
                              and the user's share. Walking `/commits` costs a
                              request per page for the same numbers.

  hard request budget         Unauthenticated GitHub allows 60 requests an hour.
                              At two per repository that is a real ceiling, so
                              the connector counts its own requests, stops
                              cleanly, and says how many repositories it skipped
                              rather than dying halfway with a 403.
"""
from __future__ import annotations

import base64
import re
from datetime import datetime
from typing import Any

import httpx

from packages.ingest.artifact import Artifact
from packages.ingest.connectors.base import (
    Connector,
    ConnectorError,
    Enumerated,
    NeedsCredentials,
)
from packages.ingest.funnel import FilterPolicy

API = "https://api.github.com"
TIMEOUT = 30

# Unauthenticated: 60/hour. Authenticated: 5,000/hour. The defaults keep an
# anonymous run comfortably inside the free budget with room for a retry.
MAX_REPOS_ANON = 12
MAX_REPOS_AUTH = 50
RATE_FLOOR = 4                       # stop before hitting zero, not after

MANIFESTS = (
    "package.json", "requirements.txt", "pyproject.toml", "go.mod",
    "Cargo.toml", "pom.xml", "build.gradle", "Gemfile", "composer.json",
    "Dockerfile", "docker-compose.yml",
)
MAX_TREE_PATHS = 400
MAX_README_CHARS = 20_000
MAX_MANIFEST_CHARS = 4_000


class GitHubConnector(Connector):
    kind = "github"
    stores_body = False              # a repository can always be read again
    config_fields = ("username", "token")

    def filter_policy(self) -> FilterPolicy:
        """Authorship is already proven, so one commit is enough.

        `min_revisions=2` was the default here and it was the wrong instrument.
        The rule exists for document stores, where a revision count of one means
        a file was created and never returned to. A repository is not a file: a
        single commit routinely lands a finished project, because `git init &&
        git add . && git commit` is how a weekend build reaches GitHub, and a
        hackathon account is mostly made of exactly that shape.

        What actually distinguishes a project from a dump is checked earlier and
        more precisely — `enumerate` already refuses forks, empty repositories,
        and anything with no commits by this person at all.
        """
        return FilterPolicy(min_size_bytes=0, min_revisions=1, require_authorship=True)

    def refresh_config(self, connection: dict) -> dict | None:
        """Re-read the account from the username stored at connect time.

        No token: it was used for one request and discarded, which is the whole
        point of not persisting it. An anonymous refresh sees public repositories
        and a smaller rate budget, and says so in its notes rather than quietly
        reading less.
        """
        label = (connection or {}).get("account_label") or ""
        username = label.strip().lstrip("@")
        return {"username": username} if username else None

    # --- stage 1 -------------------------------------------------------------

    def enumerate(self, config: dict) -> Enumerated:
        username = (config.get("username") or "").strip().lstrip("@")
        token = (config.get("token") or "").strip() or None
        if not username:
            raise ConnectorError("A GitHub username is required.")

        session = _Session(token)
        result = Enumerated(account_label=f"@{username}")
        limit = MAX_REPOS_AUTH if token else MAX_REPOS_ANON

        repos = session.get_json(
            f"{API}/users/{username}/repos",
            params={"per_page": 100, "sort": "pushed", "type": "owner"},
        )
        if not isinstance(repos, list):
            raise ConnectorError(f"Unexpected response listing repos for @{username}.")
        if not repos:
            result.notes.append(f"@{username} has no public repositories.")
            return result

        considered = 0
        for repo in repos:
            if considered >= limit:
                result.notes.append(
                    f"Stopped at {limit} repositories"
                    + ("." if token else " — add a personal access token to raise the "
                                        "GitHub rate limit and read more.")
                )
                break
            if session.remaining is not None and session.remaining <= RATE_FLOOR:
                result.notes.append(
                    f"GitHub rate limit reached after {considered} repositories. "
                    "It resets hourly; a personal access token raises it from 60 "
                    "to 5,000 requests."
                )
                break

            if repo.get("fork"):
                result.notes.append(f"{repo['name']}: fork, skipped.")
                continue
            if repo.get("size", 0) == 0:
                result.notes.append(f"{repo['name']}: empty, skipped.")
                continue

            considered += 1
            try:
                artifact = self._describe(session, username, repo)
            except ConnectorError as exc:
                result.notes.append(f"{repo['name']}: {exc}")
                continue
            if artifact is None:
                result.notes.append(
                    f"{repo['name']}: no commits by @{username}, skipped."
                )
                continue
            result.add(artifact, None)

        if not result.items and not result.notes:
            result.notes.append("Nothing readable was found.")
        return result

    def _describe(self, session: "_Session", username: str, repo: dict) -> Artifact | None:
        owner = repo["owner"]["login"]
        name = repo["name"]
        full = repo["full_name"]

        contributors = session.get_json(
            f"{API}/repos/{full}/contributors", params={"per_page": 100}, default=[]
        )
        mine = 0
        for c in contributors or []:
            if (c.get("login") or "").lower() == username.lower():
                mine = int(c.get("contributions") or 0)
                break
        if mine == 0:
            return None

        total_commits = sum(int(c.get("contributions") or 0) for c in contributors or [])
        languages = session.get_json(f"{API}/repos/{full}/languages", default={}) or {}

        signals: dict[str, Any] = {
            "commits_by_user": mine,
            "contributor_count": len(contributors or []),
            "stars": int(repo.get("stargazers_count") or 0),
            "forks": int(repo.get("forks_count") or 0),
            "open_issues": int(repo.get("open_issues_count") or 0),
            "repo_size_kb": int(repo.get("size") or 0),
        }
        if total_commits:
            signals["total_commits"] = total_commits
            # A share is derived from two measurements, so it is itself measured.
            signals["authored_share"] = round(mine / total_commits, 3)
        if languages:
            ranked = sorted(languages.items(), key=lambda kv: -kv[1])
            signals["primary_language"] = ranked[0][0]
            signals["language_count"] = len(ranked)
            signals["language_bytes"] = dict(ranked[:8])
        if repo.get("license"):
            signals["license"] = repo["license"].get("spdx_id") or repo["license"].get("key")
        if repo.get("topics"):
            signals["topics"] = repo["topics"][:20]
        if repo.get("homepage"):
            signals["homepage"] = repo["homepage"]
        if repo.get("archived"):
            signals["archived"] = True

        return Artifact(
            source_kind=self.kind,
            source_id=full,
            title=name,
            external_url=repo.get("html_url"),
            mime_type=None,                       # a repository is not a document
            authored_by_user=True,
            collaborator_count=len(contributors or []) or 1,
            revision_count=mine,
            first_touched_at=_ts(repo.get("created_at")),
            last_touched_at=_ts(repo.get("pushed_at")),
            size_bytes=int(repo.get("size") or 0) * 1024,
            # More than one contributor means somebody else's commits sit
            # alongside yours in a record neither of you controls.
            third_party_reviewed=len(contributors or []) > 1,
            signals=signals,
            raw_ref={
                "owner": owner,
                "repo": name,
                "full_name": full,
                "default_branch": repo.get("default_branch") or "main",
                "description": (repo.get("description") or "")[:400],
            },
        )

    # --- stage 4 -------------------------------------------------------------

    def fetch_body(self, artifact: Artifact, config: dict) -> str | None:
        """README, file tree, and manifests — bounded by construction.

        Not the repository's source. A structural view plus the author's own
        description is what an extractor needs to say what was built; shipping
        the code itself would blow the context window and add little, since the
        measurable facts already arrived as signals.
        """
        ref = artifact.raw_ref or {}
        full = ref.get("full_name")
        if not full:
            return None

        session = _Session((config.get("token") or "").strip() or None)
        branch = ref.get("default_branch") or "main"
        parts: list[str] = [f"# Repository: {full}"]
        if ref.get("description"):
            parts.append(f"Description: {ref['description']}")

        readme = session.get_json(f"{API}/repos/{full}/readme", default=None)
        if isinstance(readme, dict) and readme.get("content"):
            try:
                text = base64.b64decode(readme["content"]).decode("utf-8", "replace")
                parts.append("\n## README\n" + text[:MAX_README_CHARS])
            except (ValueError, TypeError):
                pass

        tree = session.get_json(
            f"{API}/repos/{full}/git/trees/{branch}",
            params={"recursive": "1"}, default=None,
        )
        paths: list[str] = []
        if isinstance(tree, dict):
            paths = [
                e["path"] for e in (tree.get("tree") or [])
                if e.get("type") == "blob"
            ]
            shown = paths[:MAX_TREE_PATHS]
            parts.append(
                f"\n## Files ({len(paths)} total"
                + (f", first {len(shown)} shown" if len(paths) > len(shown) else "")
                + ")\n" + "\n".join(shown)
            )

        for manifest in MANIFESTS:
            if manifest not in paths:
                continue
            blob = session.get_json(
                f"{API}/repos/{full}/contents/{manifest}", default=None
            )
            if isinstance(blob, dict) and blob.get("content"):
                try:
                    text = base64.b64decode(blob["content"]).decode("utf-8", "replace")
                except (ValueError, TypeError):
                    continue
                parts.append(f"\n## {manifest}\n{text[:MAX_MANIFEST_CHARS]}")
            if session.remaining is not None and session.remaining <= RATE_FLOOR:
                break

        return "\n".join(parts) if len(parts) > 1 else None


# --- HTTP ---------------------------------------------------------------------


class _Session:
    """A thin GitHub client that tracks its own rate-limit headroom."""

    def __init__(self, token: str | None) -> None:
        self.token = token
        self.remaining: int | None = None
        self.headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "CareerIT",
        }
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def get_json(self, url: str, *, params: dict | None = None, default: Any = ...) -> Any:
        try:
            with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
                r = client.get(url, headers=self.headers, params=params)
        except httpx.RequestError as exc:
            raise ConnectorError(f"GitHub is unreachable ({exc}).") from exc

        raw_remaining = r.headers.get("x-ratelimit-remaining")
        if raw_remaining is not None and raw_remaining.isdigit():
            self.remaining = int(raw_remaining)

        if r.status_code == 200:
            return r.json()
        if r.status_code == 404 and default is not ...:
            return default
        if r.status_code == 404:
            raise ConnectorError(
                "No such GitHub user. Check the spelling — it is the name in "
                "github.com/<name>, not an email."
            )
        if r.status_code == 401:
            raise NeedsCredentials(
                "GitHub rejected that token. Generate a new one with `public_repo` "
                "(or `repo` for private repositories) at github.com/settings/tokens."
            )
        if r.status_code == 403 and self.remaining == 0:
            raise ConnectorError(
                "GitHub's hourly rate limit is used up. It resets within the hour; "
                "a personal access token raises it from 60 to 5,000 requests."
            )
        if r.status_code == 403:
            raise ConnectorError("GitHub refused the request (403).")
        if default is not ...:
            return default
        raise ConnectorError(f"GitHub returned HTTP {r.status_code}.")


_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T")


def _ts(value: str | None) -> datetime | None:
    if not value or not _ISO.match(value):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
