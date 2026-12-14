# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Version Information
Read the package version and supported Python versions from `pyproject.toml`.

## Development Commands

### Package Installation

```bash
uv sync --locked --group dev --group docs
```

### Testing

```bash
uv run pytest tests/ -v
uv run pytest tests/test_fitted_rules.py tests/test_fit_contract.py
uv run pytest tests/ --runslow --runstress
```

### Code Quality
```bash
# Run linting (passes with 0 errors)
ruff check optimal_cutoffs/

# Apply code formatting
ruff format optimal_cutoffs/

# Run docstring linting (Google style, no baseline — it must come back clean)
uvx --from pydoclint==0.9.1 pydoclint optimal_cutoffs/

# Type checking
uv run pyright

# Full py-canon conformance sweep
uvx preen check --strict
```

### Examples

```bash
uv run --group docs sphinx-build -W docs docs/_build/html
```

The gallery runs the scripts in `docs/examples/`. See `docs/user_guide.rst`
for the current package structure, prediction rules and scoring conventions.

## Architecture Overview

The root exports in `optimal_cutoffs/__init__.py` and the examples in
`README.md` are the starting points for user code. Use
`optimize_thresholds(y_true, y_score, ...)` for cutoffs and
`optimize_decisions(y_score, cost_matrix)` for general actions. Both return
an `OptimizationResult`. Apply it with `fit.predict(new_scores)`.

- `api.py` routes requests. `validation.py` resolves tasks and handles
  input checks shared with `cv/`. Resolve the task before splitting folds.
- `core.py` defines the result, fitted rule, task and averaging options.
  Check the rule separately from the search. For example, coordinate
  ascent can fit either largest-margin or highest-eligible decisions.
- `binary.py`, `multiclass.py` and `multilabel.py` fit observed labels.
  `piecewise.py` implements the sorted scan and `optimize.py` contains
  numerical solvers. `metrics_core.py` owns metric definitions and direction.
- `expected.py` scores expected counts. `joint.py` searches multiclass cutoffs.
  `bayes_core.py` implements cost and utility decisions.
- The public namespaces are `algorithms`, `bayes`, `cv` and `metrics`.

## Development Notes

### Key Design Principles
- **Performance**: Prioritize O(n log n) algorithms where possible
- **Robustness**: Comprehensive input validation and error handling
- **Flexibility**: Support multiple optimization strategies and metrics
- **Compatibility**: Maintain backward compatibility while adding new features

### Testing Strategy
- **Unit tests**: Core functionality with edge cases
- **Property-based tests**: Mathematical properties using Hypothesis
- **Integration tests**: End-to-end workflows and API compatibility
- **Performance tests**: Algorithmic complexity verification
- **Regression tests**: Prevent breaking changes

### Code Organization Best Practices
- **Modular design**: Separate concerns (optimization, metrics, validation)
- **Registry pattern**: Extensible metric system
- **Type safety**: Comprehensive type annotations
- **Documentation**: Docstrings follow Google style (py-canon standard)
- **Error handling**: Informative error messages with context

### Performance Considerations

Use `method="auto"` for ordinary calls. Binary scans take O(n log n).
For the limits of exact search and the bound reported by approximate
expected multiclass search, see `docs/joint_cutoffs.rst`.
