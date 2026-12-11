# testigo-recall-mcp

MCP server that exposes a pre-scanned codebase knowledge base to AI agents. Instead of reading source files directly, agents query pre-extracted facts about code behavior, design decisions, and assumptions — saving time and tokens.

Works with Claude Code, Cursor, Windsurf, and any MCP-compatible client.

## Installation

```bash
pip install testigo-recall-mcp
```

## Configuration

### GitHub Releases (default)

Auto-downloads knowledge base `.db` files from a GitHub release:

```json
{
  "mcpServers": {
    "testigo-recall": {
      "command": "testigo-recall-mcp",
      "env": {
        "TESTIGO_RECALL_REPO": "owner/repo",
        "GITHUB_TOKEN": "ghp_..."
      }
    }
  }
}
```

### Azure Blob Storage

Downloads `.db` files from an Azure Blob Storage container. Auth uses your existing `az login` session — no secrets needed:

```json
{
  "mcpServers": {
    "testigo-recall": {
      "command": "testigo-recall-mcp",
      "env": {
        "TESTIGO_RECALL_AZURE_URL": "https://account.blob.core.windows.net/container"
      }
    }
  }
}
```

Auth priority: SAS token > `az login` bearer token > public container.

### Local files

Point directly at local `.db` files (useful for development/demos):

```json
{
  "mcpServers": {
    "testigo-recall": {
      "command": "testigo-recall-mcp",
      "env": {
        "TESTIGO_RECALL_DB_PATH": "/path/to/knowledge.db"
      }
    }
  }
}
```

All backends can be combined — DBs are merged at startup.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `TESTIGO_RECALL_REPO` | GitHub repo(s), comma-separated (e.g. `owner/repo`). Auto-downloads from `knowledge-base` release tag. |
| `TESTIGO_RECALL_AZURE_URL` | Azure Blob Storage container URL(s), comma-separated. |
| `TESTIGO_RECALL_AZURE_SAS` | Optional SAS token for Azure (read+list). Not needed if `az login` is active. |
| `TESTIGO_RECALL_DB_PATH` | Local `.db` file path(s) or directories, comma-separated. A directory contributes every `*.db` in it. |
| `TESTIGO_RECALL_MAX_RESULT_BYTES` | Byte budget for one tool answer's JSON (default `56320`, minimum `4096`). |
| `TESTIGO_RECALL_FORGE_HOSTS` | Self-hosted git hosts to build source links for, as `host=flavor` pairs: `git.example.org=gitlab,code.example.org=github`. Flavors: `github`, `gitlab`, `bitbucket`, `azure`. |
| `GITHUB_TOKEN` | GitHub token for private repos. Public repos work without auth. |

## Tools

The server exposes 6 tools to AI agents:

### `search_codebase`
Full-text search across the knowledge base. Returns facts ranked by relevance. Supports semicolon-separated multi-query batching (e.g. `"auth login; session JWT; middleware"`).

- `query` — search keywords
- `category` — optional filter: `behavior`, `design`, or `assumption`
- `min_confidence` — confidence threshold 0.0-1.0
- `limit` — max results per keyword group (default: 20); a batched call returns at most 65
- `repo_name` — optional filter to scope to one repository

Each keyword group runs as its own search and the groups share the cap evenly, so write one group per distinct facet of the question. Common function words (`how`, `to`, `the`, …) are ignored.

### `get_module_facts`
Deep dive into a specific module. `list_modules(repo_name)` returns the `(repo, module_id)` pairs.

- `module_id` — e.g. `SCAN:backend/app/api` or `PR-123`
- `repo_name` — the repository the module belongs to. Module IDs are unique per repo only; an unscoped ID found in several repos is answered with the list of those repos instead of a mix of their facts.

### `get_recent_changes`
Most recently extracted facts, across the knowledge base or for one repository.

- `category` — optional filter
- `limit` — number of results (default: 10)
- `repo_name` — optional filter to scope to one repository

### `get_component_impact`
Blast radius analysis — shows what depends on a component and what it depends on.

- `component_name` — file path or service name (e.g. `api_service.py`), matched by substring
- `limit` — max dependency edges (default: 50, max 500). When more match, the edges shown are spread across repos.

### `list_modules`
Lists all scanned modules in the knowledge base. Call without arguments for a compact repo summary.

- `repo_name` — optional repository filter
- `limit` — max modules listed for one repo (default: 300)

### `get_repo_dependencies`
Cross-repo dependency graph from package manifests (go.mod, package.json).

- `repo_name` — optional filter
- `direction` — `outgoing`, `incoming`, or `both`

## How It Works

The knowledge base contains pre-extracted facts organized by category:

- **behavior** — what the code does (triggers, outcomes)
- **design** — how it's built (decisions, patterns, trade-offs)
- **assumption** — what it expects (invariants, prerequisites)

Facts come from two sources:
- **SCAN facts** (`SCAN:module/path`) — current state of a module, refreshed automatically
- **PR facts** (`PR-123`) — what a specific PR changed, preserved as history

The server uses SQLite with FTS5 full-text search for fast, relevance-ranked queries.

### What an answer looks like

Tool answers are compact JSON followed by short plain-text footers. The JSON is cut to a byte budget from the least relevant end (a footer says so when that happens), so one broad query cannot overflow the agent's context. The footers tell the agent what to do next: cite the source files, which commit each repo's facts reflect (`as_of`), and — after an unscoped search whose hits sit mostly in one repo — to make one follow-up scoped to that repo.

Each tool also declares a result-size ceiling just above that budget (`_meta["anthropic/maxResultSizeChars"]`), so Claude Code keeps a full answer inline instead of moving it to a file the agent has to re-read.

### Source links

When the scanner recorded where a repo lives, answers carry one link template per repo, pinned to the scanned commit:

```
🔗 Source links — when you cite a file, give the user its link: replace {path} with a path from 'source_files'.
  my-app → https://github.com/acme/my-app/blob/<sha>/{path}
```

The agent fills in `{path}` from a fact's `source_files`, so the user gets a clickable link to the code the fact was extracted from. GitHub, GitLab, Bitbucket Cloud and Azure DevOps are recognized out of the box; add self-hosted hosts with `TESTIGO_RECALL_FORGE_HOSTS`. A repo on an unknown host gets no link, never a guessed one. Knowledge bases written by an older scanner simply have no link footer until they are rescanned.

### Server instructions

MCP clients truncate server instructions (Claude Code keeps 4,096 characters), so the usage rules are kept under 2,048 characters and come first. The repo catalog follows them only while the whole text fits; a larger knowledge base gets a one-line repo count instead of a catalog cut mid-list.

## Multi-repo support

All backends support multiple repositories in a single MCP server instance. Each repo gets its own `.db` file, stored in a shared location (GitHub release, Azure container, or local directory). The server downloads all `.db` files and merges them into a unified knowledge base at startup. An empty or unreadable file is skipped with a warning; the rest are still served.

```
knowledge-base/
  ├── frontend-app.db
  ├── backend-api.db
  ├── shared-lib.db
  └── infrastructure.db
```

Use `list_modules()` to see all available repos, and `repo_name` parameter on `search_codebase` to scope queries.
