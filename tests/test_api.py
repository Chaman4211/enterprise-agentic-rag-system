import pytest
from httpx import ASGITransport, AsyncClient

from src.api import create_app


class FakeAgent:
    def ask(self, message, thread_id="default"):
        if message == "trigger error":
            raise ValueError("Invalid research question.")
        return f"Answer for: {message}"

    async def astream(self, message, thread_id="default"):
        if message == "trigger error":
            raise ValueError("Invalid research question.")
        yield {"type": "status", "message": "Retrieving research documents..."}
        yield {"type": "token", "content": "Research "}
        yield {"type": "token", "content": "answer"}
        yield {"type": "final", "answer": "Research answer"}


@pytest.fixture
def test_app():
    return create_app(agent=FakeAgent())


@pytest.mark.asyncio
async def test_health_endpoint(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        response = await client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_chat_endpoint_returns_answer_and_thread_id(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/chat",
            json={"message": "Explain machine learning.", "thread_id": "test-1"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Answer for: Explain machine learning.",
        "thread_id": "test-1",
    }


@pytest.mark.asyncio
async def test_chat_endpoint_rejects_invalid_agent_query(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/chat",
            json={"message": "trigger error"},
        )

    assert response.status_code == 400
    assert "Invalid research question" in response.json()["detail"]


@pytest.mark.asyncio
async def test_chat_endpoint_validates_empty_message(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        response = await client.post("/api/chat", json={"message": ""})

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_stream_endpoint_emits_status_tokens_final_and_done(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "Explain machine learning."},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: status\n" in response.text
    assert "event: token\n" in response.text
    assert "Research " in response.text
    assert "event: final\n" in response.text
    assert "event: done\n" in response.text


@pytest.mark.asyncio
async def test_stream_endpoint_emits_error_event(test_app):
    async with AsyncClient(
        transport=ASGITransport(app=test_app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/api/chat/stream",
            json={"message": "trigger error"},
        )

    assert response.status_code == 200
    assert "event: error\n" in response.text
    assert "Invalid research question" in response.text


@pytest.mark.asyncio
async def test_lifespan_initializes_agent_once(monkeypatch):
    import src.api as api

    created_agents = []

    def fake_agent_factory():
        agent = FakeAgent()
        created_agents.append(agent)
        return agent

    monkeypatch.setattr(api, "CorrectiveRAGAgent", fake_agent_factory)

    application = create_app()

    assert application.state.agent is None
    assert created_agents == []

    async with application.router.lifespan_context(application):
        assert len(created_agents) == 1
        assert application.state.agent is created_agents[0]

    assert len(created_agents) == 1


@pytest.mark.asyncio
async def test_lifespan_preserves_injected_agent(monkeypatch):
    import src.api as api

    def unexpected_factory():
        raise AssertionError("Injected agent should be preserved.")

    monkeypatch.setattr(api, "CorrectiveRAGAgent", unexpected_factory)

    injected_agent = FakeAgent()
    application = create_app(agent=injected_agent)

    async with application.router.lifespan_context(application):
        assert application.state.agent is injected_agent
