# Releasing Evalon

This repository uses a single Python package at the repository root.

1. Update the version in `pyproject.toml`.
2. Run `uv lock`, `uv run ruff check evalon`, and `uv build`.
3. Review the contents of `dist/` and install the wheel in a clean environment
   before publishing it.
4. Create a GitHub release with concise user-facing notes and publish the
   validated package through the selected package registry.

Do not publish local SQLite files, `.env` files, or recordings that contain
customer or provider data.
