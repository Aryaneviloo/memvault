# Decisions

## Decision: Replace sentence-transformers with fastembed for local embeddings

### Problem
`memvault` used `sentence-transformers` (PyTorch-based) for local BGE-small embeddings, gated behind the optional `[local]` extra (`pip install 'eviloomemvault[local]'`). This meant:
- Users had to install a large PyTorch dependency (~800MB+) just for local embeddings.
- The `[local]` extra was an extra installation step and a source of confusion/missing-extra errors.

### Decision
Swap `sentence-transformers` for `fastembed` (ONNX Runtime-based, no PyTorch) and ship local BGE-small embeddings in **core**. Plain `pip install eviloomemvault` now includes local embeddings by default; the `[local]` extra is removed.

### Why fastembed
- **No PyTorch / torch**: `fastembed` uses ONNX Runtime. `pip list | grep -i torch` returns empty in a fresh venv with the memvault wheel installed (see evidence below).
- **Same model, same quality**: Both use `BAAI/bge-small-en-v1.5` (384-dim). Verified below.
- **Smaller install**: ONNX Runtime is much lighter than PyTorch.
- **Same API surface**: `LocalEmbedder` keeps the `BaseEmbedder` interface (`embed`, `embed_query`, `dimensions`), so all callers (`provider.py`, `api/dependencies.py`, `cli/main.py`, `mcp_server/server.py`, `memvault.py`, tests) required **no code changes**.

### Cosine-similarity verification (old vs new)
Tested 10 sentence pairs with `BAAI/bge-small-en-v1.5`. Max absolute difference across all pairs: **0.000410**.

| # | Sentence pair | Old (sentence-transformers) | New (fastembed) | Diff |
|---|---|---|---|---|
| 1 | 'user loves to code in python' vs 'programming language preference' | 0.708009 | 0.707755 | 0.000254 |
| 2 | 'User likes python' vs 'he likes burmese python' | 0.772726 | 0.772622 | 0.000104 |
| 3 | 'User hates snakes' vs 'User hates snakes' | 1.000000 | 1.000000 | 0.000000 |
| 4 | 'I prefer dark mode' vs 'dark mode is my choice' | 0.960210 | 0.960167 | 0.000043 |
| 5 | 'The weather is nice today' vs 'It is raining outside' | 0.793977 | 0.793717 | 0.000260 |
| 6 | 'Buy milk and eggs' vs 'Grocery shopping list' | 0.705158 | 0.704894 | 0.000264 |
| 7 | 'Machine learning is fun' vs 'AI is interesting' | 0.801896 | 0.801777 | 0.000118 |
| 8 | 'Cook pasta for dinner' vs 'Fix the car engine' | 0.434801 | 0.434610 | 0.000192 |
| 9 | 'Read a book before bed' vs 'Sleep early tonight' | 0.737888 | 0.737478 | 0.000410 |
| 10 | 'Walk the dog in the park' vs 'Take the dog for a walk' | 0.881197 | 0.881037 | 0.000160 |

### Evidence: torch check on installed package
Built `dist/eviloomemvault-0.4.1-py3-none-any.whl`, installed it into a fresh venv:

```
$ ./memvault_test_venv/bin/pip list | grep -i torch
EMPTY - no torch packages found
```

Packages installed include `fastembed-0.9.1` and `onnxruntime-1.23.2`, but **no `torch`**.

### Files changed
- `src/memvault/embeddings/local.py`: `sentence_transformers` → `fastembed.TextEmbedding`; removed stale HF token env lines; `dimensions` now reads `self._model.embedding_size`; install hints updated to `pip install 'eviloomemvault'`.
- `pyproject.toml`: `fastembed>=0.9.0` moved to core `dependencies`; `[local]` extra and `sentence-transformers>=3.0` removed.
- `docker/dockerfile`: `pip install -e .` (no `.[local]`); model pre-download uses `fastembed`.
- `.github/workflows/ci.yml`: removed `local` from install extras.
- `cli/main.py`, `README.md`, `docs/getting-started.md`, `docs/architecture.md`: `[local]` references removed/updated.
- `CHANGELOG.md`: `[Unreleased]` entry added.
- `DECISIONS.md`: this document.

### Trade-offs / notes
- fastembed downloads its ONNX model once on first use (67MB), cached locally. Requires outbound internet on first run (or pre-download via Docker build).
- The `docker/dockerfile` already pre-downloads the model at image build time, so containers work offline after build.
- Embedding behavior is numerically equivalent to sentence-transformers for BGE-small (verified above).