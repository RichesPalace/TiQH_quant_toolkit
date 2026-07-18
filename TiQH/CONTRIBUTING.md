# Contributing to TiQH

Thanks for your interest in contributing to TiQH, part of RichesPalace.

## How to contribute

1. Fork the repository and create a feature branch.
2. Keep changes focused — one feature/fix per pull request.
3. Add or update tests in `tests/` for any new or changed behavior.
4. Run the test suite locally before opening a PR: `pip install -e ".[dev]"` then `pytest -v`.
5. Document new tools or research in the appropriate folder (`research/`, `tiqh/strategies/`, `docs/`).
6. Open a pull request with a clear description of the change and its motivation.

## Code style

- Python code should follow PEP 8, with type hints on public functions.
- Prefer clear, well-commented code over cleverness, especially in research implementations.
- Every public function should have a docstring explaining parameters and return values.

## Reporting issues

Use GitHub Issues to report bugs, propose features, or ask questions.

## Code of Conduct

Be respectful and constructive. Harassment or abusive behavior will not be tolerated.
