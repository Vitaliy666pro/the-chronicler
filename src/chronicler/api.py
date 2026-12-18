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
    """Build the app; the default client is checked before uvicorn starts."""
    service = chronicler or default_chronicler()
    app = FastAPI(title="The Chronicler", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": service.settings.model}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest) -> AskResponse:
        return service.ask(body)

    return app
