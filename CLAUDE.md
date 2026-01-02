# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What is EXO?

EXO is a distributed AI inference system that connects devices into a cluster and distributes model inference workloads across them. It runs an OpenAI-compatible API at http://localhost:52415 with a web dashboard.

## Commands

```bash
# Development workflow (requires `just` and `nix` installed)
just fmt          # Format code (via nix fmt)
just lint         # Lint with ruff --fix
just test         # Run pytest (excludes slow tests by default)
just check        # Type check with basedpyright (strict mode)
just sync         # Sync Python dependencies

# Direct commands (when just/nix unavailable)
uv run ruff check --fix             # Lint
uv run pytest src                   # Run tests

# Running a single test
uv run pytest src/exo/path/to/test_file.py::test_function_name -v

# Running slow tests
uv run pytest -m slow src

# Run exo
uv run exo                # Start node with API
uv run exo -m             # Force as master
uv run exo -v -v          # Verbose logging

# Build dashboard (SvelteKit)
just build-dashboard

# Rebuild Rust bindings after Rust changes
just rust-rebuild
```

## Architecture

EXO uses **Event Sourcing** with **Erlang-style message passing**. Each logical module communicates via topics.

### Systems

| System | Purpose |
|--------|---------|
| **Master** | Orders events through a single writer, executes placement |
| **Worker** | Schedules work on a node, gathers system information |
| **Runner** | Executes inference in isolated process for fault-tolerance |
| **API** | FastAPI server exposing OpenAI-compatible endpoints |
| **Election** | Distributed master election algorithm |

### Topics (Message Channels)

- **Commands**: API/Worker instruct master (placement, catchup requests)
- **Local Events**: All nodes write, master reads and orders
- **Global Events**: Master writes, all nodes read and fold into State
- **Election Messages**: Nodes negotiate master
- **Connection Messages**: mDNS-discovered hardware connections

### Design Principles

- **Events are past tense, Commands are imperative** - "node is using 300GB RAM" is an event; "place this model" is a command
- **Pure functions** - same inputs produce same outputs, no hidden state
- **Explicit data flow** - destructure and construct new data, don't mutate in place
- **Classes for state or actors** - `CamelCaseModel` for data, `System` for Erlang-style actors

### Key Directories

- `src/exo/master/` - Master system, API, placement logic
- `src/exo/worker/` - Worker system, inference engines, model downloads
- `src/exo/shared/types/` - Pydantic models (api, events, commands, tasks, memory)
- `src/exo/routing/` - libp2p networking, topic management
- `rust/` - Rust crates (networking via libp2p, system monitoring, pyo3 bindings)
- `dashboard/` - SvelteKit + Svelte 5 + Tailwind web interface

## Code Style Requirements

### Strict Typing

- basedpyright strict mode is enforced - no `type: ignore` without documentation
- Use `Literal[...]` for enum-like sets
- Use `typing.NewType` for primitive wrappers (zero runtime cost)
- Add `type: str` field to serializable objects to distinguish identity

### Pydantic

- Centralize `ConfigDict` with `frozen=True` and `strict=True`
- Use `Annotated[Base, Field(discriminator='variant')]` for discriminated unions
- Subclass Pydantic's `UUID4` for custom ID types

### Pure Functions

- Every function should be referentially transparent: same inputs = same outputs
- Put side-effects in injectable "effect handlers"; keep core logic pure
- Classes wrap fixed state to prevent unsafe mutation; methods provide safe interface

### Error Handling

- Catch exceptions only where you can handle them meaningfully
- Document in docstrings where exceptions are expected to be handled and why
- Eliminate try-catch through type-level discipline when possible

### Naming

- Descriptive names only - no 3-letter acronyms or non-standard contractions
- Function signature alone should convey purpose

### Comments

- Remove redundant comments after changes
- Only keep comments for complex code segments adding relevant context

## Commit Messages

Format: `type: Subject line (50 chars max)`

Types: `feature`, `bugfix`, `refactor`, `test`, `documentation`, `chore`

- Imperative mood: "Add feature" not "Added feature"
- Capitalize subject, no trailing period
- Separate subject from body with blank line

## Technology Stack

- **Python 3.13+** with strict basedpyright
- **Rust nightly** (edition 2024) for networking/system monitoring
- **MLX** for Apple Silicon inference (CPU-only on Linux)
- **FastAPI + Pydantic** for API layer
- **libp2p** (Rust) for P2P networking
- **SvelteKit 2 + Svelte 5** for dashboard

## Dependencies

Do not add new dependencies without approval. Only use libraries common in production environments.
