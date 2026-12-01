# PatchForge — Reverse-Mutation Coding Task Factory

**Innodata AI Hackathon 2026 — Track 1: Coding Task Factory**

PatchForge is a deterministic **Reverse-Mutation ("Repo-Surgical") Task Factory** that transforms real, battle-tested open-source Python repositories into verified, difficulty-tiered coding benchmarks—and evaluates frontier LLMs with structured failure diagnostics.

---

## Why Reverse-Mutation?

Instead of asking an LLM to invent toy coding problems from scratch (which often produces ambiguous specs or broken environments), PatchForge:
1. **Ingests & Verifies (`ingest.py`):** Clones a pinned commit of a real OSS repo, provisions an isolated per-repo `.venv` (supporting `pyproject.toml`, PEP 735 `[dependency-groups]`, and `requirements*.txt`), and verifies 100% of baseline tests pass.
2. **Mines & Tiers Targets (`miner.py`):** Parses source and test files with Python's `ast` module, filters out untested code, and classifies targets into **Difficulty Tiers**:
   - `tier_1_isolated`: Standalone functions with low internal dependencies.
   - `tier_2_stateful`: Class methods (`self`/`cls`) or moderate-dependency functions.
   - `tier_3_multi_file`: Cross-module or multi-test-file targets.
3. **Surgically Excises & Proves Red→Green (`mutator.py`):** Spins up an isolated `git worktree`, replaces the target body with `raise NotImplementedError(...)`, captures the exact reverse diff (`gold_patch_diff`), and **proves**:
   - **Red:** Mutated repo fails specific tests.
   - **Green:** Applying `gold_patch_diff` restores 100% passing tests.
4. **Synthesizes & Audits Specs (`spec_synth.py`):** Generates a realistic GitHub issue ticket from the signature, docstring, and failing test expectations, then audits `ambiguity_score` (0.0–1.0) for parameter/exception coverage and zero code leaks.
5. **Evaluates & Diagnoses Models (`evaluator.py`, `reporter.py`, `llm_client.py`):** Benchmarks models in fresh Git worktrees using a **circular round-robin Groq API key pool** (`GROQ_API_KEYS` with automatic `401`/`403`/`429` failover) and classifies failures (`syntax_or_import`, `signature_mismatch`, `hallucinated_api`, `logic_or_edge_case`, `timeout`).
6. **Exports Harbor v0.25.x Task Packages (`harbor.py`):** Packages every validated task into Harbor's standardized containerized layout (`task.toml`, `instruction.md`, `environment/Dockerfile` + `stub.patch`, `solution/solve.sh`, `tests/test.sh`).

---

## Quickstart

```bash
# 1. Install in virtual environment
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Configure comma-separated Groq API keys (optional, for --use-groq)
copy .env.example .env

# 3. Run unit & integration tests (24 tests)
.venv\Scripts\python.exe -m pytest -v

# 4. Run end-to-end task generation + Harbor export + multi-model benchmark (compulsory repo: pallets/click)
.venv/Scripts/python.exe -m task_factory.cli \
  --repo https://github.com/pallets/click.git \
  --max-tasks 4 \
  --isolated-venv \
  --use-groq \
  --models openai/gpt-oss-20b,openai/gpt-oss-120b

# 5. Launch the Vercel-inspired Web Dashboard
.venv/Scripts/python.exe -m task_factory.web --port 8080
```

---

## Live Benchmark Snapshot (`pallets/click`)

- **Generated Tasks:** `4` (exported to `artifacts/harbor_tasks/`)
- **Red→Green Proven Valid:** `4 / 4` (100%)
- **Average Ambiguity Score:** `1.0 / 1.0`

| Model | Tier 1 (Isolated) | Overall | Failure Breakdown |
| :--- | :---: | :---: | :--- |
| `openai/gpt-oss-120b` | 1/4 (25%) | **1/4 (25%)** | `1 syntax_or_import`, `2 logic_or_edge_case` |
| `openai/gpt-oss-20b` | 1/4 (25%) | **1/4 (25%)** | `1 syntax_or_import`, `1 logic_or_edge_case`, `1 hallucinated_api` |
