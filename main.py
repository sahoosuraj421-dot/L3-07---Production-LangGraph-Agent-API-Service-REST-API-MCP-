"""Root ASGI entrypoint re-exporting ``app.main:app``."""

from app.main import app

__all__ = ["app"]
