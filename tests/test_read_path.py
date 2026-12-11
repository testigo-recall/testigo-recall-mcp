"""Tests for the read path: query building, answer shaping and the tools."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from unittest import mock

import pytest

from testigo_recall_mcp import presentation as p
from testigo_recall_mcp import server
from testigo_recall_mcp.storage.db import (
    Database,
    _SCHEMA,
    _build_fts_query,
    _escape_like,
    _filter_stopwords,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _add_module(conn: sqlite3.Connection, repo: str, module: str, facts: list[tuple[str, str]],
                timestamp: str = "2026-01-01T10:00:00+00:00") -> None:
    conn.execute(
        "INSERT OR REPLACE INTO pr_analyses (pr_id, repo, timestamp, files, kinds, triggered_by) "
        "VALUES (?, ?, ?, '[]', '[]', 'scan-run-1')",
        (module, repo, timestamp),
    )
    for summary, detail in facts:
        conn.execute(
            "INSERT INTO facts (pr_id, repo, category, summary, detail, confidence, source, source_files, symbols) "
            "VALUES (?, ?, 'behavior', ?, ?, 0.9, 'scan', ?, '[]')",
            (module, repo, summary, detail, json.dumps([f"src/{module.split(':')[-1]}.py"])),
        )


@pytest.fixture
def kb(tmp_path: Path):
    """A served knowledge base; yields the raw connection for seeding."""
    db = Database(tmp_path / "kb.db")
    with mock.patch.object(server, "_db", db):
        yield db._conn
    db.close()


def _payload(answer: str) -> list[dict]:
    return json.loads(answer.split("\n\n", 1)[0])


# ---------------------------------------------------------------------------
# Server instructions
# ---------------------------------------------------------------------------

class TestInstructions:
    def test_static_rules_fit_the_narrow_client_cut(self):
        assert len(p.STATIC_INSTRUCTIONS) <= p.STATIC_INSTRUCTIONS_BUDGET

    def test_small_catalog_rides_inline(self):
        lines = [f"- repo-{i} (10 facts): a service" for i in range(5)]
        text = p.build_instructions(lines)
        assert "AVAILABLE REPOSITORIES" in text
        assert "repo-4" in text
        assert len(text) <= p.CLIENT_INSTRUCTIONS_CAP

    def test_large_catalog_becomes_a_count_line(self):
        lines = [f"- repo-{i} (10 facts): " + "x" * 200 for i in range(120)]
        text = p.build_instructions(lines)
        assert len(text) <= p.CLIENT_INSTRUCTIONS_CAP
        assert "120 repos are indexed" in text
        assert "repo-0" not in text
        # A pointer to list_modules made agents open with a catalog dump.
        assert "list_modules" not in text[len(p.STATIC_INSTRUCTIONS):]

    def test_full_catalog_stays_available_for_uncapped_consumers(self):
        lines = [f"- repo-{i} (10 facts): " + "x" * 200 for i in range(120)]
        assert "repo-119" in p.catalog_block(lines)

    def test_no_catalog_is_just_the_rules(self):
        assert p.build_instructions([]) == p.STATIC_INSTRUCTIONS


# ---------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------

class TestQueryBuilding:
    def test_stopwords_are_dropped(self):
        assert _filter_stopwords("how to add to cart".split()) == ["add", "cart"]

    def test_all_stopword_query_is_kept(self):
        assert _filter_stopwords(["how", "to"]) == ["how", "to"]

    def test_quote_inside_a_word_is_escaped(self):
        assert _build_fts_query(['foo"bar', "baz"]) == '"foo""bar" OR "baz"'

    def test_like_escape_covers_the_escape_character(self):
        assert _escape_like(r"a\_b%") == r"a\\\_b\%"

    def test_stopwords_do_not_drag_in_unrelated_facts(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [("Adds an item to the cart", "cart add")])
        _add_module(kb, "docs", "SCAN:guide", [("How to deploy the service to production", "deploy")])
        kb.commit()
        hits = server._get_db().search("how to add to cart")
        assert [h["repo"] for h in hits] == ["shop"]

    def test_quoted_word_searches_through_fts(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [("Adds an item to the cart", "cart add")])
        kb.commit()
        db = server._get_db()
        with mock.patch.object(db, "_like_search", side_effect=AssertionError("fell back to LIKE")):
            assert db.search('cart "quoted') != []


# ---------------------------------------------------------------------------
# Answer shaping
# ---------------------------------------------------------------------------

class TestAnswerShaping:
    def test_round_robin_spreads_the_cap_across_queries(self):
        per_query = [[{"q": q, "rank": r} for r in range(20)] for q in range(4)]
        merged = p.merge_round_robin(per_query, 65)
        assert len(merged) == 65
        per_q = [sum(1 for m in merged if m["q"] == q) for q in range(4)]
        assert max(per_q) - min(per_q) <= 1
        assert [m["q"] for m in merged[:4]] == [0, 1, 2, 3]

    def test_round_robin_handles_uneven_lists(self):
        merged = p.merge_round_robin([[{"id": 1}], [], [{"id": 2}, {"id": 3}]], 10)
        assert [m["id"] for m in merged] == [1, 2, 3]

    def test_budget_drops_the_tail_and_keeps_one(self):
        items = [{"repo": "r", "summary": "x" * 500, "n": i} for i in range(20)]
        payload, kept = p.marshal_within_budget(items, 4096)
        assert 0 < kept < 20
        assert len(payload.encode("utf-8")) <= 4096
        assert [i["n"] for i in json.loads(payload)] == list(range(kept))

        _, kept_one = p.marshal_within_budget([{"summary": "x" * 9000}], 4096)
        assert kept_one == 1

    def test_budget_cuts_by_relevance_before_grouping(self):
        # Relevance order alternates repos; the weakest item is repo "a".
        items = [{"repo": "ab"[i % 2], "summary": "x" * 500, "n": i} for i in range(21)]
        payload, kept = p.present_within_budget(items, 4096)
        served = json.loads(payload)
        assert sorted(i["n"] for i in served) == list(range(kept))
        repos = [i["repo"] for i in served]
        assert repos == sorted(repos)  # grouped, "a" first seen

    def test_slimming_keeps_the_date_and_does_not_touch_the_original(self):
        item = {"repo": "r", "timestamp": "2026-03-04T10:00:00+00:00", "triggered_by": "run"}
        slim = p.slim_for_answer([item])[0]
        assert slim == {"repo": "r", "timestamp": "2026-03-04"}
        assert item["triggered_by"] == "run"

    def test_compact_json_keeps_non_ascii_readable(self):
        assert p.dumps({"a": "žltý", "b": [1, 2]}) == '{"a":"žltý","b":[1,2]}'

    def test_interleave_by_repo(self):
        rows = [{"repo": "a", "n": i} for i in range(3)] + [{"repo": "b", "n": 9}]
        assert [(r["repo"], r["n"]) for r in p.interleave_by_repo(rows)] == [
            ("a", 0), ("b", 9), ("a", 1), ("a", 2),
        ]


class TestNudges:
    def test_concentration_needs_enough_results(self):
        assert p.repo_concentration_nudge([{"repo": "a"}] * 4) == ""

    def test_concentration_names_the_dominant_repo(self):
        items = [{"repo": "a"}] * 6 + [{"repo": "b"}] * 2
        assert "repo_name='a'" in p.repo_concentration_nudge(items)

    def test_no_concentration_without_a_dominant_repo(self):
        items = [{"repo": "a"}] * 3 + [{"repo": "b"}] * 3
        assert p.repo_concentration_nudge(items) == ""

    def test_near_synonym_groups_are_named(self):
        nudge = p.near_synonym_query_nudge(["payment gateway config", "payment gateway configs config", "refund"])
        assert "Near-synonym" in nudge and "refund" not in nudge

    def test_distinct_groups_get_no_nudge(self):
        assert p.near_synonym_query_nudge(["payment gateway", "stock reservation"]) == ""

    def test_as_of_lists_only_stamped_repos(self):
        stamps = {"a": ("0123456789abcdef", "2026-05-06T07:08:09+00:00")}
        footer = p.as_of_footer(lambda r: stamps.get(r, ("", "")), [{"repo": "a"}, {"repo": "b"}])
        assert footer == "\n\nas_of: a @ 0123456789ab (scanned 2026-05-06)"

    def test_as_of_is_silent_without_stamps(self):
        assert p.as_of_footer(lambda r: ("", ""), [{"repo": "a"}]) == ""


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class TestSearchCodebase:
    def test_answer_carries_facts_then_footers(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [("Adds an item to the cart", "cart add")])
        kb.commit()
        answer = server.search_codebase("cart")
        fact = _payload(answer)[0]
        assert fact["repo"] == "shop"
        assert fact["timestamp"] == "2026-01-01"
        assert "triggered_by" not in fact and "pr_id" not in fact
        assert "CITE SOURCES" in answer
        assert answer.endswith("what you still need to look up and why.")

    def test_empty_answer_has_no_footers(self, kb):
        answer = server.search_codebase("nothing-matches-this")
        assert answer.startswith("No facts found")
        assert "CITE SOURCES" not in answer

    def test_unscoped_concentration_prompts_a_scoped_follow_up(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [(f"Cart rule number {i} applies", "cart") for i in range(8)])
        kb.commit()
        assert "repo_name='shop'" in server.search_codebase("cart")
        assert "not repo-scoped" not in server.search_codebase("cart", repo_name="shop")

    def test_batched_groups_share_the_cap_fairly(self, kb):
        for topic in ("alpha", "beta", "gamma", "delta"):
            _add_module(kb, f"repo-{topic}", f"SCAN:{topic}", [
                (f"{topic} handler variant {i} does something unique{i}", topic) for i in range(30)
            ])
        kb.commit()
        with mock.patch.object(p, "dedup_similar_facts", lambda facts: facts):
            facts = _payload(server.search_codebase("alpha; beta; gamma; delta", limit=30))
        assert len(facts) == 65
        per_repo = {r: sum(1 for f in facts if f["repo"] == r) for r in {f["repo"] for f in facts}}
        assert len(per_repo) == 4
        assert max(per_repo.values()) - min(per_repo.values()) <= 1

    def test_as_of_footer_reads_the_watermark(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [("Adds an item to the cart", "cart add")])
        kb.execute(
            "INSERT INTO repo_watermarks (repo, last_scanned_sha, updated_at) "
            "VALUES ('shop', 'abcdef0123456789', '2026-02-03T04:05:06+00:00')"
        )
        kb.commit()
        assert "as_of: shop @ abcdef012345 (scanned 2026-02-03)" in server.search_codebase("cart")


class TestGetModuleFacts:
    def test_ambiguous_id_is_refused_with_the_repo_list(self, kb):
        _add_module(kb, "shop", "SCAN:.", [("Shop root fact", "d"), ("Shop second fact", "d")])
        _add_module(kb, "billing", "SCAN:.", [("Billing root fact", "d")])
        kb.commit()
        answer = server.get_module_facts("SCAN:.")
        assert answer.startswith("Ambiguous module_id 'SCAN:.'")
        assert "shop (2 facts)" in answer and "billing (1 facts)" in answer

    def test_repo_scope_resolves_it(self, kb):
        _add_module(kb, "shop", "SCAN:.", [("Shop root fact", "d")])
        _add_module(kb, "billing", "SCAN:.", [("Billing root fact", "d")])
        kb.commit()
        facts = _payload(server.get_module_facts("SCAN:.", repo_name="billing"))
        assert [f["summary"] for f in facts] == ["Billing root fact"]

    def test_unique_id_needs_no_scope(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [("Adds an item to the cart", "d")])
        kb.commit()
        assert _payload(server.get_module_facts("SCAN:cart"))[0]["repo"] == "shop"

    def test_missing_module_in_a_repo_points_at_list_modules(self, kb):
        assert "list_modules with repo_name='shop'" in server.get_module_facts("SCAN:x", repo_name="shop")


class TestGetRecentChanges:
    def test_repo_filter(self, kb):
        _add_module(kb, "shop", "SCAN:cart", [("Shop fact", "d")], timestamp="2026-01-01T00:00:00+00:00")
        _add_module(kb, "billing", "SCAN:inv", [("Billing fact", "d")], timestamp="2026-02-01T00:00:00+00:00")
        kb.commit()
        assert [f["repo"] for f in _payload(server.get_recent_changes())] == ["billing", "shop"]
        assert [f["repo"] for f in _payload(server.get_recent_changes(repo_name="shop"))] == ["shop"]

    def test_unknown_repo_says_so(self, kb):
        assert server.get_recent_changes(repo_name="nope").startswith("No recent facts found for repo 'nope'")


class TestGetComponentImpact:
    def _seed(self, kb, big: int = 80):
        _add_module(kb, "big", "SCAN:a", [("f", "d")])
        _add_module(kb, "small", "SCAN:b", [("f", "d")])
        for i in range(big):
            kb.execute(
                "INSERT INTO dependencies (pr_id, repo, from_component, to_component, relation) "
                "VALUES ('SCAN:a', 'big', ?, 'checkout/core', 'imports')", (f"big/file{i}",),
            )
        kb.execute(
            "INSERT INTO dependencies (pr_id, repo, from_component, to_component, relation) "
            "VALUES ('SCAN:b', 'small', 'small/consumer', 'checkout/core', 'imports')"
        )
        kb.commit()

    def test_cap_keeps_the_other_repos_edges(self, kb):
        self._seed(kb)
        answer = server.get_component_impact("checkout")
        edges = _payload(answer)
        assert len(edges) == 50
        assert any(e["repo"] == "small" for e in edges)
        assert "Showing 50 of 81 matching edges" in answer

    def test_small_result_is_returned_whole(self, kb):
        self._seed(kb, big=3)
        answer = server.get_component_impact("checkout")
        assert len(_payload(answer)) == 4
        assert "Showing" not in answer


class TestListModules:
    def test_repo_listing_is_capped(self, kb):
        for i in range(12):
            _add_module(kb, "shop", f"SCAN:m{i:02d}", [("f", "d")])
        kb.commit()
        answer = server.list_modules(repo_name="shop", limit=5)
        assert len(_payload(answer)) == 5
        assert "first 5 of 12 modules" in answer
        assert len(_payload(server.list_modules(repo_name="shop"))) == 12


# ---------------------------------------------------------------------------
# Merging sources
# ---------------------------------------------------------------------------

class TestMergeRobustness:
    def _make(self, path: Path, repo: str, sha: str | None = None) -> Path:
        conn = sqlite3.connect(str(path))
        conn.executescript(_SCHEMA)
        _add_module(conn, repo, "SCAN:mod", [(f"{repo} does things", "d")])
        if sha:
            conn.execute(
                "INSERT INTO repo_watermarks (repo, last_scanned_sha, updated_at) VALUES (?, ?, ?)",
                (repo, sha, "2026-03-03T00:00:00+00:00"),
            )
        conn.commit()
        conn.close()
        return path

    def _resolve(self, *paths: Path) -> str | None:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TESTIGO_RECALL_", "PR_IMPACT_"))}
        env["TESTIGO_RECALL_DB_PATH"] = ",".join(str(p_) for p_ in paths)
        with mock.patch.dict(os.environ, env, clear=True):
            return server._resolve_db_path()

    def _repos(self, merged: str) -> set[str]:
        conn = sqlite3.connect(merged)
        try:
            return {r[0] for r in conn.execute("SELECT DISTINCT repo FROM facts")}
        finally:
            conn.close()

    def test_empty_file_is_skipped_not_fatal(self, tmp_path: Path):
        a = self._make(tmp_path / "a.db", "alpha")
        broken = tmp_path / "broken.db"
        broken.write_bytes(b"")
        c = self._make(tmp_path / "c.db", "gamma")
        merged = self._resolve(a, broken, c)
        assert self._repos(merged) == {"alpha", "gamma"}

    def test_empty_file_first_does_not_become_the_base(self, tmp_path: Path):
        broken = tmp_path / "0-broken.db"
        broken.write_bytes(b"")
        a = self._make(tmp_path / "a.db", "alpha")
        c = self._make(tmp_path / "c.db", "gamma")
        assert self._repos(self._resolve(broken, a, c)) == {"alpha", "gamma"}

    def test_file_without_the_tables_is_skipped(self, tmp_path: Path):
        a = self._make(tmp_path / "a.db", "alpha")
        other = tmp_path / "other.db"
        conn = sqlite3.connect(str(other))
        conn.execute("CREATE TABLE unrelated (x)")
        conn.commit()
        conn.close()
        c = self._make(tmp_path / "c.db", "gamma")
        assert self._repos(self._resolve(a, other, c)) == {"alpha", "gamma"}

    def test_watermarks_survive_the_merge(self, tmp_path: Path):
        a = self._make(tmp_path / "a.db", "alpha", sha="aaa111")
        c = self._make(tmp_path / "c.db", "gamma", sha="ccc333")
        db = Database(self._resolve(a, c))
        try:
            assert db.get_repo_provenance("alpha")[0] == "aaa111"
            assert db.get_repo_provenance("gamma")[0] == "ccc333"
            assert db.get_repo_provenance("unknown") == ("", "")
        finally:
            db.close()
