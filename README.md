# Inference Playground

Python experiments for learning and benchmarking LLM inference systems.

Each topic is its own package at the project root:

```text
.
├── attention/
└── kv_cache/
```

## Setup

Install [uv](https://docs.astral.sh/uv/), then create the environment and install the project:

```bash
uv sync
```

Run code or tests from the project environment with `uv run`.

Add a dependency with:

```bash
uv add <package>
```
