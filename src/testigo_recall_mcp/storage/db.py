from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from testigo_recall_mcp.models import (
    ChangeUnit,
    Dependency,
    Fact,
    PRAnalysis,
)

_DEFAULT_DB_PATH = Path(__file__).resolve().parents[3] / "knowledge-base.db"

_SCHEMA = """\
CREATE TABLE IF NOT EXISTS pr_analyses (
    pr_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    files TEXT NOT NULL,
    kinds TEXT NOT NULL,
    triggered_by TEXT DEFAULT NULL,
    PRIMARY KEY (pr_id, repo)
);

CREATE TABLE IF NOT EXISTS dependencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pr_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    from_component TEXT NOT NULL,
    to_component TEXT NOT NULL,
    relation TEXT NOT NULL,
    FOREIGN KEY (pr_id, repo) REFERENCES pr_analyses(pr_id, repo)
);

CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pr_id TEXT NOT NULL,
    repo TEXT NOT NULL,
    category TEXT NOT NULL,
    summary TEXT NOT NULL,
    detail TEXT NOT NULL,
    confidence REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'ai',
    source_files TEXT NOT NULL DEFAULT '[]',
    symbols TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (pr_id, repo) REFERENCES pr_analyses(pr_id, repo)
);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    summary,
    detail,
    symbols,
    content=facts,
    content_rowid=id,
    tokenize='porter unicode61'
);

-- Triggers to keep FTS in sync with facts table
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, summary, detail, symbols)
    VALUES (new.id, new.summary, new.detail, new.symbols);
END;

CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, summary, detail, symbols)
    VALUES ('delete', old.id, old.summary, old.detail, old.symbols);
END;

CREATE TABLE IF NOT EXISTS repo_summaries (
    repo TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repo_dependencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_repo TEXT NOT NULL,
    to_repo TEXT NOT NULL,
    manifest TEXT NOT NULL,
    raw_import TEXT NOT NULL,
    relation TEXT NOT NULL DEFAULT 'depends_on',
    UNIQUE(from_repo, to_repo, manifest, raw_import)
);

CREATE TABLE IF NOT EXISTS repo_watermarks (
    repo TEXT PRIMARY KEY,
    last_scanned_sha TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repo_sources (
    repo TEXT PRIMARY KEY,
    git_url TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


# Common English function words dropped from FTS queries. The porter tokenizer
# keeps them in the index, so a query word like "to" (from "add to cart")
# OR-matches enormous numbers of facts and lets high-volume repos win on
# incidental overlap instead of topical relevance. Deliberately short: only
# words with no discriminating power in code-fact text — domain words
# ("add", "stock") must never appear here.
_FTS_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "to", "what", "when",
    "where", "with",
})


def _filter_stopwords(words: list[str]) -> list[str]:
    """Drop stopwords; a query made only of stopwords is kept as-is so it
    still matches something instead of becoming an empty FTS expression."""
    kept = [w for w in words if w.lower() not in _FTS_STOPWORDS]
    return kept or words


def _build_fts_query(words: list[str]) -> str:
    """OR the words as quoted FTS5 strings. A literal `"` inside a quoted
    string must be doubled, otherwise a word containing one produces an
    invalid MATCH expression (and silently falls back to the LIKE scan)."""
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in words)


def _escape_like(text: str) -> str:
    """Neutralize LIKE wildcards for a query run with ESCAPE '\\'. The escape
    character itself is escaped too — otherwise `a\\_b` reaches SQLite as a
    literal backslash followed by a LIVE `_` wildcard."""
    return "".join("\\" + ch if ch in "%_\\" else ch for ch in text)


class Database:
    def __init__(self, db_path: str | Path | None = None):
        self._path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns/indexes that may be missing in older databases."""
        c = self._conn.cursor()
        cols = {r[1] for r in c.execute("PRAGMA table_info(facts)").fetchall()}
        if "symbols" not in cols:
            c.execute("ALTER TABLE facts ADD COLUMN symbols TEXT NOT NULL DEFAULT '[]'")
            self._conn.commit()

        # Rebuild FTS5 index if it's missing the symbols column
        row = c.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='facts_fts'"
        ).fetchone()
        if row and "symbols" not in (row[0] or ""):
            c.executescript("""
                DROP TRIGGER IF EXISTS facts_ai;
                DROP TRIGGER IF EXISTS facts_ad;
                DROP TABLE IF EXISTS facts_fts;
            """)
            self._conn.executescript(_SCHEMA)
            c.execute(
                "INSERT INTO facts_fts(rowid, summary, detail, symbols) "
                "SELECT id, summary, detail, symbols FROM facts"
            )
            self._conn.commit()

        # Add triggered_by column to pr_analyses if missing (older DBs)
        pa_cols = {r[1] for r in c.execute("PRAGMA table_info(pr_analyses)").fetchall()}
        if "triggered_by" not in pa_cols:
            c.execute("ALTER TABLE pr_analyses ADD COLUMN triggered_by TEXT DEFAULT NULL")
            self._conn.commit()

        # Add repo_dependencies table if missing (older DBs)
        tables = {r[0] for r in c.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
        if "repo_dependencies" not in tables:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS repo_dependencies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_repo TEXT NOT NULL,
                    to_repo TEXT NOT NULL,
                    manifest TEXT NOT NULL,
                    raw_import TEXT NOT NULL,
                    relation TEXT NOT NULL DEFAULT 'depends_on',
                    UNIQUE(from_repo, to_repo, manifest, raw_import)
                );
            """)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def get_repo_summaries(self) -> list[dict]:
        """Get all repo summaries."""
        rows = self._conn.execute(
            "SELECT repo, summary, updated_at FROM repo_summaries ORDER BY repo"
        ).fetchall()
        return [dict(r) for r in rows]

    def save_analysis(self, analysis: PRAnalysis) -> None:
        """Save or replace a PR analysis."""
        c = self._conn.cursor()
        for table in ("facts", "dependencies", "pr_analyses"):
            c.execute(
                f"DELETE FROM {table} WHERE pr_id = ? AND repo = ?",
                (analysis.pr_id, analysis.repo),
            )

        c.execute(
            "INSERT INTO pr_analyses (pr_id, repo, timestamp, files, kinds) VALUES (?, ?, ?, ?, ?)",
            (
                analysis.pr_id,
                analysis.repo,
                analysis.timestamp.isoformat(),
                json.dumps(analysis.change.files),
                json.dumps(analysis.change.kind),
            ),
        )

        for dep in analysis.dependencies:
            c.execute(
                "INSERT INTO dependencies (pr_id, repo, from_component, to_component, relation) VALUES (?, ?, ?, ?, ?)",
                (analysis.pr_id, analysis.repo, dep.from_component, dep.to_component, dep.relation),
            )

        for fact in analysis.facts:
            c.execute(
                "INSERT INTO facts (pr_id, repo, category, summary, detail, confidence, source, source_files, symbols) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    analysis.pr_id, analysis.repo,
                    fact.category, fact.summary, fact.detail,
                    fact.confidence, fact.source,
                    json.dumps(fact.files),
                    json.dumps(fact.symbols),
                ),
            )

        self._conn.commit()

    def get_analysis(self, pr_id: str, repo: str | None = None) -> PRAnalysis | None:
        """Get a full PR analysis by ID."""
        c = self._conn.cursor()
        if repo:
            c.execute("SELECT * FROM pr_analyses WHERE pr_id = ? AND repo = ?", (pr_id, repo))
        else:
            c.execute("SELECT * FROM pr_analyses WHERE pr_id = ?", (pr_id,))
        row = c.fetchone()
        if not row:
            return None

        pr_id_val = row["pr_id"]
        repo_val = row["repo"]

        deps = [
            Dependency(from_component=r["from_component"], to_component=r["to_component"], relation=r["relation"])
            for r in c.execute(
                "SELECT * FROM dependencies WHERE pr_id = ? AND repo = ?", (pr_id_val, repo_val)
            )
        ]
        facts = [
            Fact(
                category=r["category"],
                summary=r["summary"],
                detail=r["detail"],
                confidence=r["confidence"],
                source=r["source"],
                files=json.loads(r["source_files"]) if r["source_files"] else [],
                symbols=json.loads(r["symbols"]) if r["symbols"] else [],
            )
            for r in c.execute(
                "SELECT * FROM facts WHERE pr_id = ? AND repo = ?", (pr_id_val, repo_val)
            )
        ]

        return PRAnalysis(
            pr_id=pr_id_val,
            repo=repo_val,
            timestamp=datetime.fromisoformat(row["timestamp"]),
            change=ChangeUnit(id=pr_id_val, files=json.loads(row["files"]), kind=json.loads(row["kinds"])),
            dependencies=deps,
            facts=facts,
        )

    # Stdlib / framework modules that add noise to dependency graphs
    _STDLIB_DEPS = frozenset({
        "json", "re", "os", "sys", "typing", "pathlib", "logging", "time",
        "datetime", "collections", "functools", "itertools", "enum", "abc",
        "dataclasses", "copy", "math", "hashlib", "base64", "traceback",
        "urllib", "http", "io", "contextlib", "asyncio", "threading",
        "fastapi", "pydantic", "express", "react", "vue", "next",
        "axios", "lodash", "mongoose", "sequelize",
    })

    def get_component_impact(self, component: str) -> list[dict]:
        """Find all PRs where a component appears in dependencies."""
        # Strip common extensions so "scanner.py" matches "scanner"
        stem = component.rsplit(".", 1)[0] if "." in component else component
        # Escape SQL LIKE wildcards in the stem (% and _)
        pattern = f"%{_escape_like(stem)}%"
        c = self._conn.cursor()
        rows = c.execute(
            "SELECT DISTINCT pr_id, repo, from_component, to_component, relation "
            "FROM dependencies WHERE from_component LIKE ? ESCAPE '\\' "
            "OR to_component LIKE ? ESCAPE '\\'",
            (pattern, pattern),
        ).fetchall()
        # Filter out stdlib/framework noise
        return [
            dict(r) for r in rows
            if r["from_component"] not in self._STDLIB_DEPS
            and r["to_component"] not in self._STDLIB_DEPS
        ]

    def get_recent_facts(
        self, category: str | None = None, limit: int = 20, repo_name: str | None = None,
    ) -> list[dict]:
        """Get recent facts, optionally filtered by category and/or repo."""
        query = (
            "SELECT f.pr_id, f.repo, f.category, f.summary, f.detail, "
            "f.confidence, f.source, f.source_files, f.symbols, "
            "p.timestamp, p.triggered_by "
            "FROM facts f "
            "JOIN pr_analyses p ON f.pr_id = p.pr_id AND f.repo = p.repo"
        )
        where: list[str] = []
        params: list = []
        if category:
            where.append("f.category = ?")
            params.append(category)
        if repo_name:
            where.append("f.repo = ?")
            params.append(repo_name)
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY p.timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self._conn.execute(query, params).fetchall()
        return [self._format_fact_row(r) for r in rows]

    def get_facts_by_module(self, pr_id: str, repo_name: str | None = None) -> list[dict]:
        """Get all facts for a specific module/PR.

        Module ids are unique per repo only — generic ones (SCAN:., SCAN:src)
        exist in most scanned repos — so pass repo_name whenever it is known.
        """
        query = (
            "SELECT f.pr_id, f.repo, f.category, f.summary, f.detail, "
            "f.confidence, f.source, f.source_files, f.symbols "
            "FROM facts f WHERE f.pr_id = ?"
        )
        params: list = [pr_id]
        if repo_name:
            query += " AND f.repo = ?"
            params.append(repo_name)
        query += " ORDER BY f.category, f.confidence DESC"
        rows = self._conn.execute(query, params).fetchall()
        return [self._format_fact_row(r) for r in rows]

    def get_repo_provenance(self, repo: str) -> tuple[str, str]:
        """Return (last_scanned_sha, updated_at) for a repo, ("", "") if unstamped.

        The scanner records a watermark per repo; older DBs predate the table,
        which reads as "unstamped", never as an error.
        """
        try:
            row = self._conn.execute(
                "SELECT last_scanned_sha, updated_at FROM repo_watermarks WHERE repo = ?",
                (repo,),
            ).fetchone()
        except sqlite3.OperationalError:
            return "", ""
        if not row:
            return "", ""
        return row["last_scanned_sha"] or "", row["updated_at"] or ""

    def get_repo_git_url(self, repo: str) -> str:
        """Return the remote the scanner recorded for a repo, "" when unknown
        (an older scanner, or a scan of a directory without a remote)."""
        try:
            row = self._conn.execute(
                "SELECT git_url FROM repo_sources WHERE repo = ?",
                (repo,),
            ).fetchone()
        except sqlite3.OperationalError:
            return ""
        return (row["git_url"] or "") if row else ""

    def search(
        self,
        term: str,
        category: str | None = None,
        min_confidence: float = 0.0,
        limit: int = 50,
        repo_name: str | None = None,
    ) -> list[dict]:
        """Full-text search across all facts with BM25 ranking."""
        words = _filter_stopwords(term.split())
        if not words:
            return []
        fts_query = _build_fts_query(words)

        try:
            return self._fts_search(fts_query, category, min_confidence, limit, repo_name)
        except sqlite3.OperationalError:
            return self._like_search(term, category, min_confidence, limit, repo_name)

    def _fts_search(
        self, fts_query: str, category: str | None, min_confidence: float, limit: int,
        repo_name: str | None = None,
    ) -> list[dict]:
        """Search using FTS5 with BM25 relevance ranking."""
        c = self._conn.cursor()
        query = (
            "SELECT f.pr_id, f.repo, f.category, f.summary, f.detail, "
            "f.confidence, f.source, f.source_files, f.symbols, "
            "pa.timestamp, pa.triggered_by, "
            "bm25(facts_fts, 10.0, 5.0, 15.0) AS relevance "
            "FROM facts_fts fts "
            "JOIN facts f ON f.id = fts.rowid "
            "JOIN pr_analyses pa ON pa.pr_id = f.pr_id AND pa.repo = f.repo "
            "WHERE facts_fts MATCH ?"
        )
        params: list = [fts_query]

        if repo_name:
            query += " AND f.repo = ?"
            params.append(repo_name)
        if category:
            query += " AND f.category = ?"
            params.append(category)
        if min_confidence > 0:
            query += " AND f.confidence >= ?"
            params.append(min_confidence)

        query += " ORDER BY relevance, CASE WHEN f.source = 'scan' THEN 0 ELSE 1 END, pa.timestamp DESC LIMIT ?"
        params.append(limit)

        rows = c.execute(query, params).fetchall()
        return [self._format_fact_row(r) for r in rows]

    def _like_search(
        self, term: str, category: str | None, min_confidence: float, limit: int,
        repo_name: str | None = None,
    ) -> list[dict]:
        """Fallback search using LIKE patterns."""
        c = self._conn.cursor()
        pattern = f"%{_escape_like(term)}%"
        query = (
            "SELECT f.pr_id, f.repo, f.category, f.summary, f.detail, "
            "f.confidence, f.source, f.source_files, f.symbols, "
            "pa.timestamp, pa.triggered_by "
            "FROM facts f "
            "JOIN pr_analyses pa ON pa.pr_id = f.pr_id AND pa.repo = f.repo "
            "WHERE (f.summary LIKE ? ESCAPE '\\' OR f.detail LIKE ? ESCAPE '\\')"
        )
        params: list = [pattern, pattern]

        if repo_name:
            query += " AND f.repo = ?"
            params.append(repo_name)
        if category:
            query += " AND f.category = ?"
            params.append(category)
        if min_confidence > 0:
            query += " AND f.confidence >= ?"
            params.append(min_confidence)

        query += " ORDER BY f.confidence DESC LIMIT ?"
        params.append(limit)

        rows = c.execute(query, params).fetchall()
        return [self._format_fact_row(r) for r in rows]

    def get_repo_dependencies(
        self, repo_name: str | None = None, direction: str = "both",
    ) -> list[dict]:
        """Get cross-repo dependencies.

        Args:
            repo_name: Filter to a specific repo. None returns all.
            direction: 'outgoing', 'incoming', or 'both'.
        """
        c = self._conn.cursor()
        if repo_name is None:
            rows = c.execute(
                "SELECT from_repo, to_repo, manifest, raw_import, relation "
                "FROM repo_dependencies ORDER BY from_repo, to_repo"
            ).fetchall()
        elif direction == "outgoing":
            rows = c.execute(
                "SELECT from_repo, to_repo, manifest, raw_import, relation "
                "FROM repo_dependencies WHERE from_repo = ?",
                (repo_name,),
            ).fetchall()
        elif direction == "incoming":
            rows = c.execute(
                "SELECT from_repo, to_repo, manifest, raw_import, relation "
                "FROM repo_dependencies WHERE to_repo = ?",
                (repo_name,),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT from_repo, to_repo, manifest, raw_import, relation "
                "FROM repo_dependencies WHERE from_repo = ? OR to_repo = ?",
                (repo_name, repo_name),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _format_fact_row(row: sqlite3.Row) -> dict:
        """Format a DB row into a self-describing dict for AI consumption."""
        d = dict(row)
        if "source_files" in d:
            d["source_files"] = json.loads(d["source_files"]) if d["source_files"] else []
        if "symbols" in d:
            d["symbols"] = json.loads(d["symbols"]) if d["symbols"] else []
        return d
