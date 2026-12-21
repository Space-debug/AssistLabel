"""Allow ``python -m assistlabel`` (used by the multi-GPU worker launcher)."""

from .cli import app

if __name__ == "__main__":
    app()
