"""Evalon's observability and evaluation terminal."""


def main() -> None:
    """Launch the Textual viewer without importing it for evaluation CLI commands."""
    from evalon.tui.app import main as app_main

    app_main()


__all__ = ["main"]
