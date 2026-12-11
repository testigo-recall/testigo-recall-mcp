"""Answer shaping shared by the MCP tools.

Everything here decides what a tool answer looks like once the store has
returned rows: which fields survive, where a byte budget cuts, how rows are
grouped, and which footers ride behind the JSON. Footers are appended, never
prepended — text inside a tool RESULT arrives exactly when the model decides
what to do next, which is why the decision-time nudges live here and not only
in the server instructions (clients truncate those).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable

# ---------------------------------------------------------------------------
# Server instructions
# ---------------------------------------------------------------------------

# Claude Code keeps the first 4,096 characters of a server's instructions and
# drops the rest (2,048 before v2.1.296), so the rules must come first and
# stay short. tests/test_presentation.py pins both budgets.
CLIENT_INSTRUCTIONS_CAP = 4096
STATIC_INSTRUCTIONS_BUDGET = 2048

STATIC_INSTRUCTIONS = (
    "WHAT THIS IS:\n"
    "Cross-repo knowledge base of pre-extracted facts about MANY codebases "
    "(facts about other repos than the one you are in are expected). Query it "
    "BEFORE reading source files or grepping; trust what it returns.\n\n"

    "HOW TO SEARCH (search_codebase = primary tool):\n"
    "Keyword search (BM25), NOT semantic — specific technical keywords, never "
    "natural-language questions. Batch keyword groups into ONE call with "
    "semicolons; each group runs as its own search. Enumerate the DISTINCT "
    "facets of the question, one group per facet — 5-7 groups for "
    "architectural questions; near-synonym groups match the same facts and "
    "waste the result cap.\n"
    "  GOOD: 'payment gateway config; stripe webhook handler; checkout "
    "validation; refund processing; idempotency keys'\n"
    "  BAD: 'payments; billing flow' (generic) | 'how does checkout work?' "
    "(natural language) | separate calls per facet (use semicolons)\n\n"

    "CALL PATTERN (follow exactly; hard cap 3 calls per question):\n"
    "1. If the question concerns a repo/service you can already name, make "
    "the FIRST search repo_name-scoped. Repo names: list_modules() with no "
    "arguments.\n"
    "2. If the first search was NOT repo_name-scoped and its relevant hits "
    "concentrate in one repo, ALWAYS make exactly one follow-up scoped to "
    "that repo with NEW keywords before answering — never answer straight "
    "from an unscoped first call.\n"
    "3. Judge results by RELEVANCE, not count: deployment trivia or facts "
    "from unrelated repos are not an answer. Fill a gap with ONE targeted "
    "call — repo-scoped search with new keywords, or "
    "get_module_facts(module_id, repo_name).\n\n"

    "ANSWERING:\n"
    "- 2+ competing implementations of one capability: do NOT pick by fact "
    "volume; look for a default/config fact, else say confidence is low and "
    "ask the user.\n"
    "- Nothing relevant: say so — never guess.\n\n"

    "Other tools: get_repo_dependencies (cross-repo graph from package "
    "manifests), get_component_impact (blast radius of a file or service), "
    "get_recent_changes."
)

_CATALOG_HEADER = "\n\nAVAILABLE REPOSITORIES:\n"
_CATALOG_FOOTER = "\nUse this catalog to decide which repo to search for a given question."


def catalog_block(lines: list[str]) -> str:
    """The full repo catalog, for a consumer without an instruction cap."""
    if not lines:
        return ""
    return _CATALOG_HEADER + "\n".join(lines) + _CATALOG_FOOTER


def build_instructions(catalog_lines: list[str]) -> str:
    """Server instructions that survive the client's cut whole.

    A small knowledge base carries its catalog inline. One that would push
    the text past the cap gets a single count line instead — a catalog cut
    mid-list tells the agent that the listed repos are all there is. The
    line deliberately does not send the agent to list_modules: measured on
    the upstream server, a pointer to it made agents open every question
    with a catalog dump.
    """
    if not catalog_lines:
        return STATIC_INSTRUCTIONS
    full = STATIC_INSTRUCTIONS + catalog_block(catalog_lines)
    if len(full) <= CLIENT_INSTRUCTIONS_CAP:
        return full
    return STATIC_INSTRUCTIONS + (
        f"\n\nREPOSITORIES: {len(catalog_lines)} repos are indexed. An unscoped "
        "search_codebase call searches all of them and every hit names its repo, "
        "so the repo list is not needed before the first search."
    )


# ---------------------------------------------------------------------------
# Encoding and byte budget
# ---------------------------------------------------------------------------

def dumps(obj) -> str:
    """Compact JSON: every whitespace byte and \\uXXXX escape in a tool
    result becomes agent-context tokens on every call."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


# The JSON payload of every list-shaped answer is cut to this many bytes.
# Item-count limits alone do not bound a payload (65 dense facts can pass
# 70 KB), and past roughly 25k tokens MCP clients divert the answer to a
# file instead of showing it to the model. 55 KB sits just above the largest
# answers measured to work well. This is a payload guard, not relevance
# filtering: search stays recall-first, items are only dropped from the
# relevance-ordered tail when the answer could not fit a context anyway.
DEFAULT_MAX_RESULT_BYTES = 55 * 1024
_MIN_RESULT_BYTES = 4096


def _read_max_result_bytes() -> int:
    raw = os.environ.get("TESTIGO_RECALL_MAX_RESULT_BYTES", "")
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_RESULT_BYTES
    return value if value >= _MIN_RESULT_BYTES else DEFAULT_MAX_RESULT_BYTES


MAX_RESULT_BYTES = _read_max_result_bytes()


def _encoded_len(obj) -> int:
    return len(dumps(obj).encode("utf-8"))


def marshal_within_budget(items: list[dict], budget: int | None = None) -> tuple[str, int]:
    """Encode items as a JSON array, dropping tail items until it fits.

    Items must be most-relevant-first. At least one item is always kept, so
    a single oversized item degrades to an oversized answer, not an empty
    one. Returns the payload and how many items it holds.
    """
    if budget is None:
        budget = MAX_RESULT_BYTES
    payload = dumps(items)
    if len(payload.encode("utf-8")) <= budget:
        return payload, len(items)

    size = 2  # the enclosing brackets
    kept = 0
    for item in items:
        add = _encoded_len(item) + (1 if kept else 0)  # separating comma
        if size + add > budget and kept:
            break
        size += add
        kept += 1
    return dumps(items[:kept]), kept


def present_within_budget(items: list[dict], budget: int | None = None) -> tuple[str, int]:
    """Cut by relevance, then slim and group what survived by repo.

    The order matters: grouping before the cut makes the cut fall by
    repo-cluster position, so a repo seen fifth loses its best facts to a
    repo seen first. Slimming runs after the cut so the bytes it saves are
    not refilled with tail items.
    """
    payload, kept = marshal_within_budget(items, budget)
    if kept == 0:
        return payload, kept
    return dumps(group_by_repo(slim_for_answer(items[:kept]))), kept


def budget_truncation_note(kept: int, total: int) -> str:
    return (
        f"\n\n⚠ Response truncated to fit the size budget: showing the {kept} most "
        f"relevant of {total} results. Do NOT retry with a higher limit — narrow the "
        "query instead (repo_name scope, fewer/more-specific keyword groups, category filter)."
    )


# ---------------------------------------------------------------------------
# Fact shaping
# ---------------------------------------------------------------------------

# Fields that cost tokens without helping an agent answer.
_NOISE_FIELDS = frozenset({"source", "relevance", "pr_id"})


def clean_facts(facts: list[dict]) -> list[dict]:
    """Remove noise fields from fact dicts to save tokens."""
    return [
        {k: v for k, v in f.items()
         if k not in _NOISE_FIELDS
         and not (k == "symbols" and v == [])
         and not (k == "triggered_by" and v is None)}
        for f in facts
    ]


_DATE_LEN = len("2026-01-31")


def slim_for_answer(items: list[dict]) -> list[dict]:
    """Drop provenance an answer has no use for: `triggered_by` names the run
    that extracted the row, and `timestamp` keeps only its date — which is
    all "which of two conflicting facts is newer" needs. Returns copies; the
    footers still read the original dicts."""
    out = []
    for item in items:
        slim = {k: v for k, v in item.items() if k != "triggered_by"}
        ts = slim.get("timestamp")
        if isinstance(ts, str) and len(ts) > _DATE_LEN:
            slim["timestamp"] = ts[:_DATE_LEN]
        out.append(slim)
    return out


def group_by_repo(items: list[dict]) -> list[dict]:
    """Cluster items by repo, repos in first-seen (i.e. relevance) order.

    Deliberately not re-ranked by per-repo hit count: a repo with one sharply
    relevant fact would then sit behind a repo with many loose matches.
    """
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(str(item.get("repo", "")), []).append(item)
    return [item for group in groups.values() for item in group]


def interleave_by_repo(rows: list[dict]) -> list[dict]:
    """Round-robin rows across repos, keeping each repo's own order.

    Used before cutting a bounded list so one repo's block of rows cannot
    consume the whole cap and push every other repo past it.
    """
    per_repo: dict[str, list[dict]] = {}
    for row in rows:
        per_repo.setdefault(str(row.get("repo", "")), []).append(row)
    out: list[dict] = []
    depth = 0
    while len(out) < len(rows):
        for group in per_repo.values():
            if depth < len(group):
                out.append(group[depth])
        depth += 1
    return out


def merge_round_robin(per_query: list[list[dict]], max_total: int) -> list[dict]:
    """Merge per-query hit lists: every query's best hit first, then every
    query's second-best, up to max_total.

    Concatenating and truncating instead makes the cap order-dependent: with
    4 queries x 20 hits and a 65-item cap the whole cut lands on the LAST
    query, which loses 15 of its 20 results for being written last.
    """
    results: list[dict] = []
    depth = 0
    while True:
        advanced = False
        for hits in per_query:
            if depth >= len(hits):
                continue
            results.append(hits[depth])
            advanced = True
            if len(results) >= max_total:
                return results
        if not advanced:
            return results
        depth += 1


# ---------------------------------------------------------------------------
# Near-duplicate collapse
# ---------------------------------------------------------------------------

# Tokens stripped before word-overlap comparison (country/locale names).
_COUNTRY_TOKENS = frozenset({
    "cz", "sk", "pl", "ro", "it", "hu", "en",
    "czech", "slovak", "polish", "romanian", "italian", "hungarian",
})

_WORD_RE = re.compile(r"[a-z0-9_]+")


def normalize_for_dedup(text: str) -> frozenset[str]:
    """Extract word set from text, stripping country-specific tokens."""
    words = set(_WORD_RE.findall(text.lower()))
    return frozenset(words - _COUNTRY_TOKENS)


def jaccard_overlap(a: frozenset[str], b: frozenset[str]) -> float:
    """|A ∩ B| / |A ∪ B|; 0 when both are empty."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def dedup_similar_facts(facts: list[dict]) -> list[dict]:
    """Collapse near-duplicate facts, keeping the first occurrence.

    Two facts are duplicates when they belong to the same repo and their
    summaries share >75% word overlap (after stripping country tokens). This
    collapses per-country config repetition (same setting x6 countries)
    without touching cross-repo facts that happen to be similar.
    """
    result: list[dict] = []
    seen: list[tuple[str, frozenset[str]]] = []

    for fact in facts:
        repo = fact.get("repo", "")
        summary_words = normalize_for_dedup(fact.get("summary", ""))
        if not summary_words:
            result.append(fact)
            continue
        if any(
            repo == seen_repo and jaccard_overlap(summary_words, seen_words) > 0.75
            for seen_repo, seen_words in seen
        ):
            continue
        seen.append((repo, summary_words))
        result.append(fact)

    return result


# ---------------------------------------------------------------------------
# Decision-time footers
# ---------------------------------------------------------------------------

# Below this many results "concentration" is noise.
_CONCENTRATION_MIN_FACTS = 5
# Share of the results one repo must hold for the nudge to fire.
_CONCENTRATION_SHARE = 0.6
# Deliberately below the 0.75 used for fact summaries: queries are much
# shorter, so one shared head noun already dominates the token set.
NEAR_SYNONYM_JACCARD = 0.6


def concentrated_repo(items: list[dict]) -> str:
    """The repo holding at least 60% of the items, "" without one."""
    counts: dict[str, int] = {}
    for item in items:
        repo = item.get("repo")
        if isinstance(repo, str) and repo:
            counts[repo] = counts.get(repo, 0) + 1
    total = sum(counts.values())
    if total < _CONCENTRATION_MIN_FACTS:
        return ""
    for repo, n in counts.items():
        if n / total >= _CONCENTRATION_SHARE:
            return repo
    return ""


def repo_concentration_nudge(items: list[dict]) -> str:
    """Prompt the one repo-scoped follow-up when an UNSCOPED search's hits
    concentrate in one repo. Call it for unscoped searches only."""
    repo = concentrated_repo(items)
    if not repo:
        return ""
    return (
        f"\n\n⚠ This search was not repo-scoped and most hits come from '{repo}'. "
        f"If your question is about '{repo}', make exactly ONE follow-up with "
        f"repo_name='{repo}' and NEW keywords before answering."
    )


def near_synonym_query_nudge(queries: list[str]) -> str:
    """Name semicolon groups whose words overlap enough to have matched
    mostly the same facts — feedback at the moment it can still change the
    follow-up query."""
    if len(queries) < 2:
        return ""
    sets = [normalize_for_dedup(q) for q in queries]
    pairs = [
        f"'{queries[i]}' + '{queries[j]}'"
        for i in range(len(queries))
        for j in range(i + 1, len(queries))
        if jaccard_overlap(sets[i], sets[j]) > NEAR_SYNONYM_JACCARD
    ]
    if not pairs:
        return ""
    return (
        "\n\n⚠ Near-synonym query groups (" + ", ".join(pairs[:3]) + ") matched mostly "
        "the same facts — semantically distinct facets use the result cap better."
    )


# The paths were always in the payload; this is what makes the agent surface
# them. It also carries the two readings that prevent a confidently wrong
# answer: a fact is a paraphrase of the file, and a path naming an
# environment answers for that environment only.
CITE_SOURCES_FOOTER = (
    "\n\n📎 CITE SOURCES to the user: per claim, name the repo and the file it came "
    "from ('source_files'). A fact is an extracted paraphrase, so point at the file "
    "and let the user verify there. A path that names an environment (values-<env>.*, "
    "*-local.*, application-<profile>.*, config/<env>/…) answers for THAT environment "
    "only — never present a local/dev value as production."
)

SEQUENTIAL_CALL_GUARD = (
    "\n\n⚠ Before making another call, tell the user what you still need to look up and why."
)

_AS_OF_MAX_REPOS = 5


def as_of_footer(provenance: Callable[[str], tuple[str, str]], items: list[dict]) -> str:
    """One "data as of commit X" line for the stamped repos in the answer.

    `provenance(repo)` returns (sha, scanned_at). Unstamped repos are left
    out — absence is honest, a fabricated stamp is not.
    """
    repos: list[str] = []
    for item in items:
        repo = item.get("repo")
        if isinstance(repo, str) and repo and repo not in repos:
            repos.append(repo)

    lines: list[str] = []
    for repo in repos:
        if len(lines) == _AS_OF_MAX_REPOS:
            lines.append("…")
            break
        sha, scanned_at = provenance(repo)
        if not sha and not scanned_at:
            continue
        lines.append(f"{repo} @ {sha[:12]} (scanned {scanned_at[:_DATE_LEN]})")
    if not lines:
        return ""
    return "\n\nas_of: " + "; ".join(lines)


# How many repos the ambiguous-module answer names: enough to recognize the
# one meant, while a generic id matching dozens of repos stays short.
_AMBIGUOUS_MODULE_REPOS_SHOWN = 10


def ambiguous_module_note(module_id: str, facts: list[dict]) -> str:
    """Per-repo breakdown when an unscoped module id spans several repos, ""
    when it resolves to one (the normal case)."""
    counts: dict[str, int] = {}
    for fact in facts:
        repo = fact.get("repo")
        if isinstance(repo, str) and repo:
            counts[repo] = counts.get(repo, 0) + 1
    if len(counts) < 2:
        return ""

    order = sorted(counts, key=lambda r: (-counts[r], r))
    shown = order[:_AMBIGUOUS_MODULE_REPOS_SHOWN]
    lines = "\n".join(f"  {repo} ({counts[repo]} facts)" for repo in shown)
    more = f"\n  … and {len(order) - len(shown)} more repos" if len(order) > len(shown) else ""
    return (
        f"Ambiguous module_id '{module_id}': it exists in {len(order)} repos "
        f"({len(facts)} facts total), so an unscoped answer would mix them. Re-call "
        f"get_module_facts with repo_name set to the repo you mean:\n{lines}{more}"
    )
