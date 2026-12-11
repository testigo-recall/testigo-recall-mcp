"""Clickable source links: one link template per repo in an answer.

The scanner records each repo's remote and the commit it scanned. From the
two this module builds a URL with a `{path}` placeholder that the agent fills
from a fact's `source_files`. A template per repo, not a URL per fact: the
answer budget pays for it once instead of once per file.

No link beats a guessed one. A remote on a host whose URL scheme is unknown,
or one that does not look like a repository address, yields nothing.
"""

from __future__ import annotations

import os
import re
from typing import Callable
from urllib.parse import urlsplit

# {base} is the repo's web address, {ref} the scanned commit (HEAD when the
# stamp is missing or malformed, which every forge below resolves to the
# default branch).
_TEMPLATES = {
    "github": "{base}/blob/{ref}/{{path}}",
    "gitlab": "{base}/-/blob/{ref}/{{path}}",
    "bitbucket": "{base}/src/{ref}/{{path}}",
}
_AZURE = "azure"
FLAVORS = frozenset(_TEMPLATES) | {_AZURE}

_KNOWN_HOSTS = {
    "github.com": "github",
    "gitlab.com": "gitlab",
    "bitbucket.org": "bitbucket",
    "dev.azure.com": _AZURE,
}
_AZURE_SSH_HOST = "ssh.dev.azure.com"

# Self-hosted forges: "git.example.org=gitlab,code.example.org=github".
FORGE_HOSTS_ENV = "TESTIGO_RECALL_FORGE_HOSTS"

# The remote comes out of a downloaded database and ends up in text the agent
# reads, so it is held to what a repository path can contain. Anything else
# (spaces, quotes, braces, a sentence) is refused instead of escaped.
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9._~%-]+$")
_MAX_URL_LEN = 300

_HEX_SHA = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")

_MAX_REPOS = 5


def _configured_hosts() -> dict[str, str]:
    hosts: dict[str, str] = {}
    for pair in os.environ.get(FORGE_HOSTS_ENV, "").split(","):
        host, _, flavor = pair.partition("=")
        host, flavor = host.strip().lower(), flavor.strip().lower()
        if host and flavor in FLAVORS:
            hosts[host] = flavor
    return hosts


def web_base(git_url: str) -> tuple[str, str]:
    """Return (web address, forge flavor) for a recorded remote, ("", "") when
    it cannot be linked.

    Credentials, query and fragment are dropped here as well as in the
    scanner: a database may come from an older scanner or another tool.
    """
    raw = (git_url or "").strip()
    if not raw or len(raw) > _MAX_URL_LEN:
        return "", ""
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return "", ""

    segments = [s for s in parts.path.split("/") if s]
    if segments and segments[-1].endswith(".git"):
        segments[-1] = segments[-1][: -len(".git")]
    if not all(_SAFE_SEGMENT.match(s) for s in segments):
        return "", ""

    configured = _configured_hosts()
    if host in configured:
        # An operator who names a host vouches for it, plain http included.
        if parts.scheme not in ("http", "https"):
            return "", ""
        flavor, scheme = configured[host], parts.scheme
    elif parts.scheme != "https":
        return "", ""
    elif host == _AZURE_SSH_HOST:
        # git@ssh.dev.azure.com:v3/<org>/<project>/<repo>
        if len(segments) != 4 or segments[0] != "v3":
            return "", ""
        org, project, repo = segments[1:]
        return f"https://dev.azure.com/{org}/{project}/_git/{repo}", _AZURE
    elif host in _KNOWN_HOSTS:
        flavor, scheme = _KNOWN_HOSTS[host], "https"
    else:
        return "", ""

    if flavor == _AZURE:
        if "_git" not in segments[:-1]:
            return "", ""
    elif len(segments) < 2:
        return "", ""

    netloc = f"{host}:{port}" if port else host
    return f"{scheme}://{netloc}/" + "/".join(segments), flavor


def is_commit_sha(sha: str) -> bool:
    return bool(_HEX_SHA.match(sha or ""))


def file_link_template(base: str, flavor: str, sha: str) -> str:
    """The repo's file URL with a literal `{path}` placeholder, pinned to the
    scanned commit so the link shows the code the fact was extracted from."""
    if not base or flavor not in FLAVORS:
        return ""
    pinned = is_commit_sha(sha)
    if flavor == _AZURE:
        version = f"&version=GC{sha}" if pinned else ""
        return f"{base}?path=/{{path}}{version}&_a=contents"
    return _TEMPLATES[flavor].format(base=base, ref=sha if pinned else "HEAD")


def source_links_footer(
    git_url_of: Callable[[str], str],
    provenance: Callable[[str], tuple[str, str]],
    items: list[dict],
) -> str:
    """One template line per linkable repo in the answer, "" when none is."""
    repos: list[str] = []
    for item in items:
        repo = item.get("repo")
        if isinstance(repo, str) and repo and repo not in repos:
            repos.append(repo)

    lines: list[str] = []
    for repo in sorted(repos):
        if len(lines) == _MAX_REPOS:
            lines.append("  …")
            break
        base, flavor = web_base(git_url_of(repo))
        if not base:
            continue
        sha, _ = provenance(repo)
        lines.append(f"  {repo} → {file_link_template(base, flavor, sha)}")
    if not lines:
        return ""
    return (
        "\n\n🔗 Source links — when you cite a file, give the user its link: replace "
        "{path} with a path from 'source_files'.\n" + "\n".join(lines)
    )
