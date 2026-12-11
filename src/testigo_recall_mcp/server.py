"""MCP server for testigo-recall.

Exposes the codebase knowledge base as tools that any MCP-compatible
AI agent (Claude Code, Cursor, Windsurf, etc.) can call directly.

On startup the server automatically downloads the latest knowledge base
from one of the supported backends — no external tools required.

Backends (configure via env vars):
  GitHub Releases:    TESTIGO_RECALL_REPO=owner/repo  (+ GITHUB_TOKEN for private repos)
  Azure Blob Storage: TESTIGO_RECALL_AZURE_URL=https://account.blob.core.windows.net/container
                      Auth: az CLI session (az login) > SAS token > public container
                      Optional: TESTIGO_RECALL_AZURE_SAS=sv=...&se=...&sp=rl&sig=...
  Local files:        TESTIGO_RECALL_DB_PATH=/path/to/db1.db,/path/to/db2.db
                      Directories are expanded to all *.db files inside:
                      TESTIGO_RECALL_DB_PATH=/path/to/db-folder

All backends can be used simultaneously — DBs are merged at startup.

Usage:
    testigo-recall-mcp                # stdio transport (default)
    TESTIGO_RECALL_REPO=owner/repo testigo-recall-mcp
    TESTIGO_RECALL_AZURE_URL=https://acct.blob.core.windows.net/kb testigo-recall-mcp
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from testigo_recall_mcp import presentation as _p
from testigo_recall_mcp import sourcelink as _sl
from testigo_recall_mcp.storage.db import Database, _SCHEMA

logger = logging.getLogger(__name__)

# Kept under their old names: other code and tests import them from here.
_STATIC_INSTRUCTIONS = _p.STATIC_INSTRUCTIONS
_clean_facts = _p.clean_facts
_normalize_for_dedup = _p.normalize_for_dedup
_dedup_similar_facts = _p.dedup_similar_facts

_db: Database | None = None


def _sync_db_from_github(repo: str, cache_dir: Path) -> list[Path]:
    """Download all .db assets from a GitHub release.

    Uses the GitHub API directly — no external tools required.
    Public repos work without auth. Private repos need GITHUB_TOKEN
    or GH_TOKEN environment variable.

    Returns list of downloaded file paths (empty on failure).
    """
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    dl_headers = {"Accept": "application/octet-stream"}
    if token:
        dl_headers["Authorization"] = f"token {token}"

    try:
        # Step 1: Find all .db assets via the GitHub API
        api_url = f"https://api.github.com/repos/{repo}/releases/tags/knowledge-base"
        api_headers = {"Authorization": f"token {token}"} if token else {}
        req = urllib.request.Request(api_url, headers=api_headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            release = json.loads(resp.read())

        db_assets = [a for a in release.get("assets", []) if a["name"].endswith(".db")]
        if not db_assets:
            logger.warning("No .db assets in release for %s", repo)
            return []

        # Step 2: Download each asset
        paths: list[Path] = []
        for asset in db_assets:
            db_path = cache_dir / asset["name"]
            try:
                req = urllib.request.Request(asset["url"], headers=dl_headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    db_path.write_bytes(resp.read())
                logger.info("Downloaded %s from %s", asset["name"], repo)
                paths.append(db_path)
            except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError) as e:
                logger.warning("Failed to download %s from %s: %s", asset["name"], repo, e)
        return paths
    except urllib.error.HTTPError as e:
        logger.warning("Could not access release for %s: HTTP %d", repo, e.code)
        return []
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        logger.warning("Could not access release for %s: %s", repo, e)
        return []


def _get_azure_bearer_token() -> str | None:
    """Get an OAuth bearer token from the Azure CLI session (az login).

    Calls 'az account get-access-token' to retrieve a token scoped to
    Azure Storage. This works when the developer is logged in via 'az login'
    — no secrets or SAS tokens needed.

    Returns the bearer token string, or None if az CLI is unavailable or
    the user isn't logged in.
    """
    try:
        az_cmd = shutil.which("az") or "az"
        result = subprocess.run(
            [az_cmd, "account", "get-access-token", "--resource", "https://storage.azure.com", "--output", "json"],
            capture_output=True, text=True, timeout=15,
        )
        if result.returncode != 0:
            logger.debug("az CLI auth failed (returncode %d): %s", result.returncode, result.stderr.strip())
            return None
        data = json.loads(result.stdout)
        token = data.get("accessToken")
        if token:
            logger.info("Using Azure CLI auth (az login)")
        return token
    except FileNotFoundError:
        logger.debug("az CLI not installed — skipping Azure CLI auth")
        return None
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as e:
        logger.debug("az CLI auth failed: %s", e)
        return None


def _sync_db_from_azure_blob(
    container_url: str,
    sas_token: str,
    cache_dir: Path,
    bearer_token: str | None = None,
) -> list[Path]:
    """Download all .db blobs from an Azure Blob Storage container.

    Uses the Azure Blob REST API directly — no Azure SDK required.

    Auth priority (first that works wins):
      1. SAS token (if provided)
      2. Bearer token (pre-fetched from az CLI, passed by caller)
      3. No auth (for public containers)

    Args:
        container_url: Full container URL, e.g. https://acct.blob.core.windows.net/container
        sas_token: SAS token string (can be empty for CLI auth or public containers)
        cache_dir: Local directory to store downloaded .db files
        bearer_token: Pre-fetched Azure CLI bearer token (avoids repeated az CLI calls)

    Returns list of downloaded file paths (empty on failure).
    """
    # Normalize: strip trailing slash from URL, strip leading '?' from SAS
    container_url = container_url.rstrip("/")
    sas_token = sas_token.lstrip("?")

    def _make_url(base_url: str) -> str:
        """Append SAS token to URL if available."""
        if sas_token:
            sep = "&" if "?" in base_url else "?"
            return f"{base_url}{sep}{sas_token}"
        return base_url

    def _make_request(url: str) -> urllib.request.Request:
        """Create a request with appropriate auth headers."""
        req = urllib.request.Request(url)
        if bearer_token:
            req.add_header("Authorization", f"Bearer {bearer_token}")
            req.add_header("x-ms-version", "2020-10-02")
        return req

    try:
        # Step 1: List all blobs in the container
        list_url = _make_url(f"{container_url}?restype=container&comp=list")
        req = _make_request(list_url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_body = resp.read()

        root = ET.fromstring(xml_body)
        # Azure Blob List XML: <EnumerationResults><Blobs><Blob><Name>...</Name></Blob></Blobs></EnumerationResults>
        db_blobs: list[str] = []
        for blob_elem in root.iter("Blob"):
            name_elem = blob_elem.find("Name")
            if name_elem is not None and name_elem.text and name_elem.text.endswith(".db"):
                db_blobs.append(name_elem.text)

        if not db_blobs:
            logger.warning("No .db blobs in Azure container %s", container_url)
            return []

        # Step 2: Download each .db blob
        paths: list[Path] = []
        for blob_name in db_blobs:
            db_path = cache_dir / blob_name
            try:
                blob_url = _make_url(f"{container_url}/{blob_name}")
                req = _make_request(blob_url)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    db_path.write_bytes(resp.read())
                logger.info("Downloaded %s from Azure Blob Storage", blob_name)
                paths.append(db_path)
            except (urllib.error.HTTPError, urllib.error.URLError, OSError, TimeoutError) as e:
                logger.warning("Failed to download %s from Azure: %s", blob_name, e)
        return paths
    except urllib.error.HTTPError as e:
        logger.warning("Could not list Azure container %s: HTTP %d", container_url, e.code)
        return []
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        logger.warning("Could not access Azure container %s: %s", container_url, e)
        return []
    except ET.ParseError as e:
        logger.warning("Invalid XML response from Azure container %s: %s", container_url, e)
        return []


def _collect_sources() -> list[Path]:
    """Collect all DB sources from env vars.

    Supports comma-separated values for multiple sources:
      TESTIGO_RECALL_DB_PATH=local1.db,local2.db
      TESTIGO_RECALL_DB_PATH=/path/to/db-folder   (expands to all *.db inside)
      TESTIGO_RECALL_REPO=org/repo-a,org/repo-b
      TESTIGO_RECALL_AZURE_URL=https://acct.blob.core.windows.net/container
      TESTIGO_RECALL_AZURE_SAS=sv=...&se=...&sp=rl&sig=...

    All backends can be combined — DBs are merged at startup.
    """
    sources: list[Path] = []

    # Local DB paths (comma-separated; a directory includes all *.db files in it)
    local = os.environ.get("TESTIGO_RECALL_DB_PATH") or os.environ.get("PR_IMPACT_DB_PATH")
    if local:
        for p in local.split(","):
            p = p.strip()
            if p:
                path = Path(p)
                if path.is_dir():
                    dbs = sorted(path.glob("*.db"))
                    if dbs:
                        logger.info("Found %d DB(s) in directory %s", len(dbs), p)
                        sources.extend(dbs)
                    else:
                        logger.warning("No .db files found in directory: %s", p)
                elif path.exists():
                    sources.append(path)
                else:
                    logger.warning("Local DB not found: %s", p)

    # GitHub repos (comma-separated)
    repos = os.environ.get("TESTIGO_RECALL_REPO") or os.environ.get("PR_IMPACT_REPO")
    if repos:
        for repo in repos.split(","):
            repo = repo.strip()
            if not repo:
                continue
            cache_dir = Path.home() / ".testigo-recall" / repo.replace("/", "--")
            cache_dir.mkdir(parents=True, exist_ok=True)

            logger.info("Syncing knowledge base from %s ...", repo)
            downloaded = _sync_db_from_github(repo, cache_dir)
            if downloaded:
                sources.extend(downloaded)
            else:
                # Fallback: use any cached .db files in the directory
                cached = sorted(cache_dir.glob("*.db"))
                if cached:
                    logger.info("Using %d cached DB(s) from %s", len(cached), cache_dir)
                    sources.extend(cached)
                else:
                    logger.warning("No knowledge base available for %s", repo)

    # Azure Blob Storage (comma-separated URLs, shared SAS token)
    azure_urls = os.environ.get("TESTIGO_RECALL_AZURE_URL")
    azure_sas = os.environ.get("TESTIGO_RECALL_AZURE_SAS", "")
    if azure_urls:
        # Pre-fetch bearer token once for all Azure URLs (avoid repeated az CLI calls)
        azure_bearer: str | None = None
        if not azure_sas:
            azure_bearer = _get_azure_bearer_token()

        for url in azure_urls.split(","):
            url = url.strip()
            if not url:
                continue
            # Derive cache dir from URL: https://acct.blob.core.windows.net/container -> azure--acct--container
            try:
                parsed = urllib.parse.urlparse(url)
                account = parsed.hostname.split(".")[0] if parsed.hostname else "unknown"
                container = parsed.path.strip("/").split("/")[0] if parsed.path else "default"
                cache_key = f"azure--{account}--{container}"
            except Exception:
                # Stable fallback: use URL without scheme as cache key
                cache_key = f"azure--{url.replace('://', '--').replace('/', '--')}"

            cache_dir = Path.home() / ".testigo-recall" / cache_key
            cache_dir.mkdir(parents=True, exist_ok=True)

            logger.info("Syncing knowledge base from Azure Blob Storage: %s ...", url)
            downloaded = _sync_db_from_azure_blob(url, azure_sas, cache_dir, bearer_token=azure_bearer)
            if downloaded:
                sources.extend(downloaded)
            else:
                # Fallback: use any cached .db files in the directory
                cached = sorted(cache_dir.glob("*.db"))
                if cached:
                    logger.info("Using %d cached DB(s) from %s", len(cached), cache_dir)
                    sources.extend(cached)
                else:
                    logger.warning("No knowledge base available from Azure: %s", url)

    return sources


def _migrate_connection(conn: sqlite3.Connection) -> None:
    """Bring a raw connection's schema up-to-date (symbols col, FTS, repo_dependencies)."""
    c = conn.cursor()

    # Add symbols column if missing
    cols = {r[1] for r in c.execute("PRAGMA table_info(facts)").fetchall()}
    if "symbols" not in cols:
        c.execute("ALTER TABLE facts ADD COLUMN symbols TEXT NOT NULL DEFAULT '[]'")

    # Rebuild FTS index if it's missing the symbols column
    row = c.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='facts_fts'"
    ).fetchone()
    if row and "symbols" not in (row[0] or ""):
        c.executescript("""
            DROP TRIGGER IF EXISTS facts_ai;
            DROP TRIGGER IF EXISTS facts_ad;
            DROP TABLE IF EXISTS facts_fts;
        """)
        conn.executescript(_SCHEMA)
        c.execute(
            "INSERT INTO facts_fts(rowid, summary, detail, symbols) "
            "SELECT id, summary, detail, symbols FROM facts"
        )

    # Add triggered_by column to pr_analyses if missing
    pa_cols = {r[1] for r in c.execute("PRAGMA table_info(pr_analyses)").fetchall()}
    if "triggered_by" not in pa_cols:
        c.execute("ALTER TABLE pr_analyses ADD COLUMN triggered_by TEXT DEFAULT NULL")

    # Ensure repo_dependencies table exists (base DB may predate this feature)
    c.execute(
        "CREATE TABLE IF NOT EXISTS repo_dependencies ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "from_repo TEXT NOT NULL, "
        "to_repo TEXT NOT NULL, "
        "manifest TEXT, "
        "raw_import TEXT, "
        "relation TEXT DEFAULT 'depends_on', "
        "UNIQUE(from_repo, to_repo, raw_import))"
    )

    # Ensure repo_summaries table exists
    c.execute(
        "CREATE TABLE IF NOT EXISTS repo_summaries ("
        "repo TEXT PRIMARY KEY, "
        "summary TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )

    # Ensure repo_watermarks table exists (last scanned commit per repo)
    c.execute(
        "CREATE TABLE IF NOT EXISTS repo_watermarks ("
        "repo TEXT PRIMARY KEY, "
        "last_scanned_sha TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )

    # Ensure repo_sources table exists (where each repo lives, for source links)
    c.execute(
        "CREATE TABLE IF NOT EXISTS repo_sources ("
        "repo TEXT PRIMARY KEY, "
        "git_url TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )


def _is_usable_kb(path: Path) -> bool:
    """True when the file is a knowledge base the merge can read.

    A 0-byte or truncated upload attaches fine and then fails the first
    SELECT with "no such table", which used to take every tool down with it.
    """
    try:
        if path.stat().st_size == 0:
            return False
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
        try:
            tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return False
    return {"pr_analyses", "facts"} <= tables


def _merge_into(target: sqlite3.Connection, source_path: Path) -> int:
    """Merge all data from source DB into target. Returns facts merged."""
    target.execute("ATTACH DATABASE ? AS src", (str(source_path),))

    # Replace pr_analyses (natural PK handles conflicts)
    # Use explicit columns to handle schema mismatches (older DBs may lack triggered_by)
    src_pa_cols = {r[1] for r in target.execute("PRAGMA src.table_info(pr_analyses)").fetchall()}
    triggered_by_expr = "triggered_by" if "triggered_by" in src_pa_cols else "NULL"
    target.execute(
        "INSERT OR REPLACE INTO pr_analyses (pr_id, repo, timestamp, files, kinds, triggered_by) "
        f"SELECT pr_id, repo, timestamp, files, kinds, {triggered_by_expr} FROM src.pr_analyses"
    )

    # Clear facts/deps for modules we're importing (avoid duplicates)
    target.execute(
        "DELETE FROM facts WHERE EXISTS ("
        "  SELECT 1 FROM src.pr_analyses s "
        "  WHERE s.pr_id = facts.pr_id AND s.repo = facts.repo"
        ")"
    )
    target.execute(
        "DELETE FROM dependencies WHERE EXISTS ("
        "  SELECT 1 FROM src.pr_analyses s "
        "  WHERE s.pr_id = dependencies.pr_id AND s.repo = dependencies.repo"
        ")"
    )

    # Insert facts (skip id — autoincrement + FTS triggers handle it)
    # Check if source DB has symbols column (older DBs may not)
    src_cols = {r[1] for r in target.execute("PRAGMA src.table_info(facts)").fetchall()}
    symbols_expr = "COALESCE(symbols, '[]')" if "symbols" in src_cols else "'[]'"
    count = target.execute(
        "INSERT INTO facts (pr_id, repo, category, summary, detail, confidence, source, source_files, symbols) "
        "SELECT pr_id, repo, category, summary, detail, confidence, source, source_files, "
        f"{symbols_expr} FROM src.facts"
    ).rowcount

    # Insert dependencies
    target.execute(
        "INSERT INTO dependencies (pr_id, repo, from_component, to_component, relation) "
        "SELECT pr_id, repo, from_component, to_component, relation "
        "FROM src.dependencies"
    )

    # Merge repo summaries (newer wins)
    try:
        target.execute(
            "INSERT OR REPLACE INTO repo_summaries "
            "SELECT * FROM src.repo_summaries"
        )
    except sqlite3.OperationalError:
        pass  # Source DB may not have repo_summaries table yet

    # Merge repo dependencies
    try:
        target.execute(
            "INSERT OR IGNORE INTO repo_dependencies "
            "(from_repo, to_repo, manifest, raw_import, relation) "
            "SELECT from_repo, to_repo, manifest, raw_import, relation "
            "FROM src.repo_dependencies"
        )
    except sqlite3.OperationalError:
        pass  # Source DB may not have repo_dependencies table yet

    # Merge scan watermarks (the commit each repo's facts reflect)
    try:
        target.execute(
            "INSERT OR REPLACE INTO repo_watermarks (repo, last_scanned_sha, updated_at) "
            "SELECT repo, last_scanned_sha, updated_at FROM src.repo_watermarks"
        )
    except sqlite3.OperationalError:
        pass  # Source DB may predate watermarks

    # Merge repo remotes (what source links are built from)
    try:
        target.execute(
            "INSERT OR REPLACE INTO repo_sources (repo, git_url, updated_at) "
            "SELECT repo, git_url, updated_at FROM src.repo_sources"
        )
    except sqlite3.OperationalError:
        pass  # Source DB may predate source links

    # Commit before detach — SQLite requires no open transactions
    target.commit()
    target.execute("DETACH DATABASE src")
    return count


def _resolve_db_path() -> str | None:
    """Determine the DB path, supporting multiple sources.

    If only one source exists, it's used directly.
    If multiple sources exist, they're merged into a temp DB.
    """
    sources = _collect_sources()

    if not sources:
        return None

    if len(sources) == 1:
        return str(sources[0])

    # One unreadable file must not take the whole knowledge base down:
    # leave it out and say so.
    usable = [s for s in sources if _is_usable_kb(s)]
    for skipped in sources:
        if skipped not in usable:
            logger.warning("Skipping %s: empty or not a knowledge base", skipped)
    if not usable:
        logger.warning("None of the %d sources is a readable knowledge base", len(sources))
        return None
    if len(usable) == 1:
        return str(usable[0])
    sources = usable

    # Multiple sources — merge into a PID-scoped temp DB to avoid
    # conflicts when multiple MCP server instances run simultaneously
    merged_path = Path(tempfile.gettempdir()) / f"testigo-recall-merged-{os.getpid()}.db"

    # Clean up stale merged DBs from dead processes
    for stale in Path(tempfile.gettempdir()).glob("testigo-recall-merged-*.db"):
        if stale == merged_path:
            continue
        try:
            stale.unlink()
        except OSError:
            pass  # still in use by another live process

    # Copy first source as base (preserves schema + FTS)
    shutil.copy2(sources[0], merged_path)
    logger.info("Base DB: %s", sources[0])

    conn = sqlite3.connect(str(merged_path), timeout=10)
    conn.row_factory = sqlite3.Row

    # Migrate base DB schema — the copied DB may predate newer columns/tables.
    # Must run BEFORE merging so INSERT targets have all expected columns.
    _migrate_connection(conn)
    conn.commit()
    try:
        for src in sources[1:]:
            try:
                count = _merge_into(conn, src)
            except sqlite3.Error as e:
                # Readable but in a shape the merge cannot take: drop what
                # this source wrote so far and keep going with the rest.
                logger.warning("Skipping %s: %s", src, e)
                conn.rollback()
                try:
                    conn.execute("DETACH DATABASE src")
                except sqlite3.Error:
                    pass
                continue
            logger.info("Merged %d facts from %s", count, src)
    finally:
        conn.close()

    logger.info("Merged %d sources into %s", len(sources), merged_path)
    return str(merged_path)


def _get_db() -> Database:
    """Lazy-init the database connection."""
    global _db
    if _db is None:
        _db = Database(_resolve_db_path())
    return _db


def _catalog_lines() -> list[str]:
    """One line per summarized repo: name, fact count, one-line description."""
    try:
        db = _get_db()
        summaries = db.get_repo_summaries()
        if not summaries:
            return []
        counts = {
            r["repo"]: r["cnt"]
            for r in db._conn.execute(
                "SELECT repo, COUNT(*) AS cnt FROM facts GROUP BY repo"
            ).fetchall()
        }
        return [
            f"- {s['repo']} ({counts.get(s['repo'], 0)} facts): {s['summary']}"
            for s in summaries
        ]
    except Exception:
        return []


def _build_catalog() -> str:
    """The full repo catalog, however long — for a consumer without an
    instruction cap. MCP clients get `_p.build_instructions` instead."""
    return _p.catalog_block(_catalog_lines())


mcp = FastMCP(
    "testigo-recall",
    instructions=_p.build_instructions(_catalog_lines()),
)

# Claude Code moves a tool result above its token limit into a file the agent
# then has to re-read, unless the tool declares a ceiling of its own. Answers
# are already cut to MAX_RESULT_BYTES; the headroom covers the footers that
# ride on top. Derived from the budget, so an override cannot outgrow it.
_RESULT_META = {"anthropic/maxResultSizeChars": _p.MAX_RESULT_BYTES + 16 * 1024}


def _tool():
    """`mcp.tool()` carrying the result-size ceiling."""
    try:
        return mcp.tool(meta=_RESULT_META)
    except TypeError:  # an mcp release that predates the `meta` argument
        return mcp.tool()


_VALID_CATEGORIES = frozenset({"behavior", "design", "assumption"})

# Hard ceiling on a batched search, whatever limit x groups works out to.
_MAX_BATCHED_RESULTS = 65


def _fact_footers(db: Database, served: list[dict]) -> str:
    """Footers every fact-returning answer carries. Never on empty answers."""
    return (
        _p.CITE_SOURCES_FOOTER
        + _sl.source_links_footer(db.get_repo_git_url, db.get_repo_provenance, served)
        + _p.as_of_footer(db.get_repo_provenance, served)
        + _p.SEQUENTIAL_CALL_GUARD
    )


@_tool()
def search_codebase(
    query: str,
    category: str | None = None,
    min_confidence: float = 0.0,
    limit: int = 20,
    repo_name: str | None = None,
) -> str:
    """Search the codebase knowledge base for facts about what the code does,
    how it's built, and what it assumes.

    Use this FIRST before reading source files. It returns pre-extracted facts
    ranked by relevance, saving significant time and tokens.

    MULTI-QUERY: Use semicolons to search multiple keyword groups in one call.
    Example: "payment gateway config; stripe webhook handler; refund processing"
    Each group runs as its own search; results are deduplicated and merged so
    every group keeps its best hits. Make each group a DISTINCT facet of the
    question — near-synonym groups match the same facts and waste the cap.

    Args:
        query: Search keywords (e.g. "authentication", "payment flow", "database connection")
            Use semicolons to batch multiple searches: "auth login; session JWT; middleware"
        category: Optional filter — "behavior" (what it does), "design" (how it's built), or "assumption" (what it expects)
        min_confidence: Minimum confidence threshold 0.0-1.0 (default: 0.0)
        limit: Max results per keyword group (default: 20). A batched call returns at most 65 results in total.
        repo_name: Optional filter to scope search to a specific repository
    """
    limit = max(1, min(limit, 100))
    min_confidence = max(0.0, min(min_confidence, 1.0))

    db = _get_db()

    queries = [q.strip() for q in query.split(";") if q.strip()]
    if not queries:
        return "Empty query. Provide search keywords."

    if len(queries) == 1:
        results = db.search(queries[0], category=category, min_confidence=min_confidence, limit=limit, repo_name=repo_name)
    else:
        # Deduplicate across groups, keeping each group's surviving hits in
        # their own list so the merge can treat the groups fairly.
        seen: set[tuple] = set()
        per_query: list[list[dict]] = []
        for q in queries:
            kept_hits: list[dict] = []
            for fact in db.search(q, category=category, min_confidence=min_confidence, limit=limit, repo_name=repo_name):
                key = (fact.get("pr_id"), fact.get("category"), fact.get("summary"))
                if key not in seen:
                    seen.add(key)
                    kept_hits.append(fact)
            per_query.append(kept_hits)
        results = _p.merge_round_robin(per_query, min(limit * len(queries), _MAX_BATCHED_RESULTS))

    if not results:
        return f"No facts found for '{query}'. Try broader keywords or remove the category filter."

    # Recall-first on purpose: everything BM25 matched is returned, with no
    # repo narrowing and no per-repo cap. Only near-duplicates collapse.
    results = _p.clean_facts(_p.dedup_similar_facts(results))

    payload, kept = _p.present_within_budget(results)
    # Footers are measured over what the caller actually receives — a
    # truncated tail cannot motivate a follow-up the caller cannot see.
    served = results[:kept]
    footers = ""
    if kept < len(results):
        footers += _p.budget_truncation_note(kept, len(results))
    if not repo_name:
        footers += _p.repo_concentration_nudge(served)
    footers += _p.near_synonym_query_nudge(queries)
    return payload + footers + _fact_footers(db, served)


@_tool()
def get_module_facts(module_id: str, repo_name: str | None = None) -> str:
    """Get all extracted facts for a specific module.

    Module IDs look like "SCAN:backend/app/api" and are unique per repo only —
    generic ones (SCAN:., SCAN:src) exist in many repos. list_modules(repo_name)
    returns (repo, module_id) pairs; pass both.

    Args:
        module_id: The module identifier (e.g. "SCAN:backend/app/api/simplified")
        repo_name: The repository the module belongs to. Without it, an id found
            in several repos is answered with the list of those repos, not facts.
    """
    db = _get_db()
    facts = db.get_facts_by_module(module_id, repo_name=repo_name)
    if not facts:
        if repo_name:
            return (
                f"No facts found for module '{module_id}' in repo '{repo_name}'. "
                f"Use list_modules with repo_name='{repo_name}' to check the module id."
            )
        return f"No facts found for module '{module_id}'. Use list_modules(repo_name) to find valid module IDs."

    # An unscoped generic id matches the whole knowledge base, and the byte
    # budget would then serve an arbitrary slice of it with no signal that
    # the module the caller meant is mostly missing. Refuse and name the repos.
    if not repo_name:
        note = _p.ambiguous_module_note(module_id, facts)
        if note:
            return note

    facts = _p.clean_facts(facts)
    payload, kept = _p.marshal_within_budget(facts)
    footers = _p.budget_truncation_note(kept, len(facts)) if kept < len(facts) else ""
    return payload + footers + _fact_footers(db, facts[:kept])


@_tool()
def get_recent_changes(
    category: str | None = None,
    limit: int = 10,
    repo_name: str | None = None,
) -> str:
    """Get the most recently extracted facts, across the knowledge base or
    for one repository.

    Useful for understanding what changed recently or getting an overview
    of a codebase.

    Args:
        category: Optional filter — "behavior", "design", or "assumption"
        limit: Number of recent facts to return (default: 10)
        repo_name: Optional filter to scope the result to a specific repository
    """
    limit = max(1, min(limit, 100))
    if category and category not in _VALID_CATEGORIES:
        return f"Invalid category '{category}'. Must be one of: {', '.join(sorted(_VALID_CATEGORIES))}."

    db = _get_db()
    facts = db.get_recent_facts(category=category, limit=limit, repo_name=repo_name)
    if not facts:
        if repo_name:
            return f"No recent facts found for repo '{repo_name}'. Use list_modules to check the repo name."
        if category:
            return f"No facts found for category '{category}'."
        return "No facts in the knowledge base yet. Run 'testigo-recall scan' first."

    facts = _p.clean_facts(facts)
    payload, kept = _p.marshal_within_budget(facts)
    footers = _p.budget_truncation_note(kept, len(facts)) if kept < len(facts) else ""
    return payload + footers + _fact_footers(db, facts[:kept])


@_tool()
def get_component_impact(component_name: str, limit: int = 50) -> str:
    """Find all modules and PRs where a specific component (file/service) appears.

    Use this to understand the blast radius of changes to a component —
    what depends on it and what it depends on.

    Args:
        component_name: File path or service name (e.g. "api_service.py", "backend/app/auth").
            Matched by substring, so a fuller path gives a narrower answer.
        limit: Max dependency edges to return (default: 50, max 500). When more
            match, the edges shown are spread across repos.
    """
    if not component_name or not component_name.strip():
        return "component_name is required. Provide a file path or service name (e.g. 'api_service.py', 'backend/app/auth')."

    # component_name is matched by substring, so a common word ("checkout")
    # can match thousands of edges in one call.
    limit = max(1, min(limit, 500))

    db = _get_db()
    impacts = db.get_component_impact(component_name)
    if not impacts:
        return f"No dependency data found for '{component_name}'. Try a shorter name or file path."

    # The raw list is ordered per repo, so a plain head cut would fill the
    # cap with the first repo and drop every other one — and for a
    # blast-radius question the cross-repo edges matter most.
    total = len(impacts)
    truncated = total > limit
    if truncated:
        impacts = _p.interleave_by_repo(impacts)[:limit]

    payload, kept = _p.marshal_within_budget(impacts)
    if kept < len(impacts):
        return (
            payload
            + _p.budget_truncation_note(kept, total)
            + f" A more specific component_name (e.g. a fuller path) narrows '{component_name}' best."
        )
    if truncated:
        return payload + (
            f"\n\n⚠ Showing {limit} of {total} matching edges, spread across repos. Pass a more "
            "specific component_name (e.g. a fuller path) to narrow the result, or a higher "
            "limit if you need more."
        )
    return payload + _p.SEQUENTIAL_CALL_GUARD


@_tool()
def list_modules(repo_name: str | None = None, limit: int = 300) -> str:
    """List scanned modules in the knowledge base.

    Without repo_name: returns a compact summary of repos with module/fact counts.
    With repo_name: returns the modules of that repo as (repo, module_id) pairs.

    Args:
        repo_name: Repository name — pass this to get the module list for one repo
        limit: Max modules to list for one repo (default: 300)
    """
    limit = max(1, min(limit, 5000))
    db = _get_db()
    c = db._conn.cursor()

    if repo_name:
        rows = c.execute(
            "SELECT pr_id, repo, COUNT(*) as fact_count "
            "FROM facts WHERE repo = ? GROUP BY pr_id, repo ORDER BY pr_id",
            (repo_name,),
        ).fetchall()
        if not rows:
            return f"No modules found for repo '{repo_name}'."
        total = len(rows)
        modules = [
            {"module_id": r["pr_id"], "repo": r["repo"], "fact_count": r["fact_count"]}
            for r in rows[:limit]
        ]
        payload, kept = _p.marshal_within_budget(modules)
        if kept < total:
            return payload + (
                f"\n\n⚠ Showing the first {kept} of {total} modules in '{repo_name}'. Use "
                "search_codebase to find specific modules instead of listing everything."
            )
        return payload

    # No filter — return compact repo summary instead of every module
    rows = c.execute(
        "SELECT repo, COUNT(DISTINCT pr_id) as modules, COUNT(*) as facts "
        "FROM facts GROUP BY repo ORDER BY repo",
    ).fetchall()
    if not rows:
        return "No modules found. Run 'testigo-recall scan' to populate the knowledge base."

    # Include repo summaries if available
    summaries_map: dict[str, str] = {}
    try:
        for s in db.get_repo_summaries():
            summaries_map[s["repo"]] = s["summary"]
    except Exception:
        pass

    repos = [
        {
            "repo": r["repo"],
            "modules": r["modules"],
            "facts": r["facts"],
            **({"summary": summaries_map[r["repo"]]} if r["repo"] in summaries_map else {}),
        }
        for r in rows
    ]
    return _p.dumps(repos)


@_tool()
def get_repo_dependencies(
    repo_name: str | None = None,
    direction: str = "both",
) -> str:
    """Get cross-repo dependency graph showing which repos depend on each other.

    Use this to understand the blast radius of changes across repositories.
    Data comes from package manifests (go.mod, package.json), not code analysis.

    Args:
        repo_name: Filter to a specific repo. Without this, returns entire graph.
        direction: "outgoing" (what this repo depends on), "incoming" (what depends on this repo), "both"
    """
    valid_directions = {"outgoing", "incoming", "both"}
    if direction not in valid_directions:
        return f"Invalid direction '{direction}'. Must be one of: {', '.join(sorted(valid_directions))}."

    db = _get_db()
    deps = db.get_repo_dependencies(repo_name=repo_name, direction=direction)
    if not deps:
        if repo_name:
            return f"No cross-repo dependencies found for '{repo_name}'."
        return "No cross-repo dependencies in the knowledge base. Run 'testigo-recall deps' to populate."

    payload, kept = _p.marshal_within_budget(deps)
    if kept < len(deps):
        return payload + (
            f"\n\n⚠ Showing the first {kept} of {len(deps)} dependency edges. Pass repo_name "
            "(and a direction) to narrow the graph."
        )
    return payload


def main() -> None:
    """Entry point for the testigo-recall-mcp command."""
    mcp.run(transport="stdio")
