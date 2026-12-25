"""FastAPI interface for the LangGraph corrective RAG agent."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.crag_graph import CorrectiveRAGAgent

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """Validate the message and conversation identifier for a chat request."""

    message: str = Field(min_length=1, max_length=10000)
    thread_id: str = Field(default="default", min_length=1, max_length=200)


def create_app(agent: Any | None = None) -> FastAPI:
    """Create the FastAPI application with an optional injected agent."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        """Initialize the research agent when the application starts."""
        if application.state.agent is None:
            application.state.agent = CorrectiveRAGAgent()
        yield

    app = FastAPI(
        title="Enterprise Agentic RAG API",
        version="1.0.0",
        description="Research assistant powered by LangGraph and ChromaDB.",
        lifespan=lifespan,
    )
    app.state.agent = agent

    def get_agent() -> Any:
        """Return the agent initialized during application startup."""
        current_agent = app.state.agent
        if current_agent is None:
            raise RuntimeError("The research agent has not been initialized.")
        return current_agent

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        """Return the API health status."""
        return {"status": "ok"}

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> dict[str, str]:
        """Run a non-streaming research request and return its answer."""
        try:
            answer = await asyncio.to_thread(
                get_agent().ask,
                request.message,
                request.thread_id,
            )
            return {"answer": answer, "thread_id": request.thread_id}
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            logger.exception("Chat request failed")
            raise HTTPException(
                status_code=500,
                detail="The research request failed.",
            ) from error

    async def event_stream(request: ChatRequest) -> AsyncIterator[str]:
        """Yield chat events encoded as server-sent event frames."""
        try:
            current_agent = get_agent()
            async for event in current_agent.astream(
                request.message,
                request.thread_id,
            ):
                event_type = event.get("type", "message")
                payload = json.dumps(event, ensure_ascii=False)
                yield f"event: {event_type}\ndata: {payload}\n\n"

            yield "event: done\ndata: {}\n\n"
        except ValueError as error:
            payload = json.dumps({"message": str(error)})
            yield f"event: error\ndata: {payload}\n\n"
        except Exception:
            logger.exception("Streaming chat request failed")
            payload = json.dumps({"message": "The streaming research request failed."})
            yield f"event: error\ndata: {payload}\n\n"

    @app.post("/api/chat/stream")
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        """Return a server-sent event response for a chat request."""
        return StreamingResponse(
            event_stream(request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
