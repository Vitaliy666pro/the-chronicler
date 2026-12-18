"""A small local HTTP surface: one health check and the question endpoint.

This is deliberately not a deployment gate: it has no sessions, no Turnstile, no
daily budget and no reader logs. Run it on localhost only or add those controls in the
deployment layer.
"""

from __future__ import annotations

from fastapi import FastAPI

from chronicler.llm.client import default_chronicler
from chronicler.llm.engine import AskRequest, AskResponse, Chronicler


def create_app(chronicler: Chronicler | None = None) -> FastAPI:
    """The app; tests pass a Chronicler built on fake clients and retrievers."""
    app = FastAPI(title="The Chronicler", version="0.1.0")

    def current() -> Chronicler:
        return chronicler or default_chronicler()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": current().settings.model}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest) -> AskResponse:
        return current().ask(body)

    return app
