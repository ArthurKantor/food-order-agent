"""Unit tests for FoodOrderAgent response typing."""

import asyncio
from contextlib import asynccontextmanager

from food_order.agent import FoodOrderAgent
from food_order.schemas import (
    AgentResponse,
    PartialAgentResponse,
    SubmitOrderSuccess,
    ToolCallInfo,
)


def test_send_returns_agent_response(monkeypatch, tmp_path):
    import food_order.agent as agent_module

    output_text = "Order submitted! Order #ORD-12345. Estimated time: 15-20 minutes."

    @asynccontextmanager
    async def fake_run_stream(message, deps, message_history):
        deps.turn_tool_calls.append(
            ToolCallInfo(
                name="submit_order",
                arguments={"items": [], "special_instructions": None},
                result=SubmitOrderSuccess(
                    success=True,
                    order_id="ORD-12345",
                    total=9.50,
                    estimated_time="15-20 minutes",
                ),
            )
        )

        class FakeStream:
            output = output_text

            async def stream_text(self, delta):
                yield output_text

            @staticmethod
            def all_messages() -> list:
                return []

        yield FakeStream()

    monkeypatch.setattr(agent_module, "_LOG_PATH", tmp_path / "conversations.jsonl")

    agent = FoodOrderAgent()
    monkeypatch.setattr(agent._agent, "run_stream", fake_run_stream)

    response = agent.send("Yes")

    assert isinstance(response, AgentResponse)
    assert response.message.startswith("Order submitted!")
    assert response.tool_calls[0].name == "submit_order"
    assert isinstance(response.tool_calls[0].result, SubmitOrderSuccess)


def test_send_streaming_streams_chunked_messages(monkeypatch, tmp_path):
    import food_order.agent as agent_module

    seen_messages: list[str] = []

    @asynccontextmanager
    async def fake_run_stream(message, deps, message_history):
        seen_messages.append(message)
        deps.turn_tool_calls = []
        output_text = f"Echo: {message}"

        class FakeStream:
            output = output_text

            async def stream_text(self, delta):
                yield output_text

            @staticmethod
            def all_messages() -> list:
                return []

        yield FakeStream()

    async def run_test() -> list[AgentResponse]:
        agent = FoodOrderAgent()
        monkeypatch.setattr(agent._agent, "run_stream", fake_run_stream)

        text_queue: asyncio.Queue[str | None] = asyncio.Queue()
        response_queue = agent.send_streaming(text_queue)

        await text_queue.put("hello")
        await text_queue.put(" world\nHow")
        await text_queue.put(" are you?")
        await text_queue.put(None)

        responses: list[AgentResponse] = []
        while True:
            item = await response_queue.get()
            response_queue.task_done()
            if item is None:
                break
            if isinstance(item, AgentResponse):
                responses.append(item)
        return responses

    monkeypatch.setattr(agent_module, "_LOG_PATH", tmp_path / "conversations.jsonl")

    responses = asyncio.run(run_test())

    assert seen_messages == ["hello world", "How are you?"]
    assert [response.message for response in responses] == [
        "Echo: hello world",
        "Echo: How are you?",
    ]
    assert all(response.tool_calls == [] for response in responses)


def test_speech_loop_uses_speech_streamer(monkeypatch):
    class FakeSpeechStreamer:
        def __init__(self) -> None:
            self.text_queue: asyncio.Queue[str | None] = asyncio.Queue()
            self.spoken: list[str] = []

        async def audio_consumer(self) -> None:
            while True:
                text = await self.text_queue.get()
                self.text_queue.task_done()
                if text is None:
                    break
                self.spoken.append(text)

        def shutdown(self) -> None:
            self.text_queue.shutdown(True)
            self.text_queue = asyncio.Queue()

    streamer = FakeSpeechStreamer()
    inputs = iter(["hello", "quit"])

    def mock_input(_: str) -> str:
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError

    def fake_send_streaming(
        text_queue: asyncio.Queue,
    ) -> "asyncio.Queue[AgentResponse | PartialAgentResponse | None]":
        q: asyncio.Queue[AgentResponse | PartialAgentResponse | None] = asyncio.Queue()

        async def _fill() -> None:
            await q.put(PartialAgentResponse(message="Echo: hello"))
            await q.put(AgentResponse(message="Echo: hello"))
            await q.put(None)

        asyncio.create_task(_fill())
        return q

    import food_order.agent as agent_module

    monkeypatch.setattr(agent_module, "input", mock_input, raising=False)

    agent = FoodOrderAgent(speech_streamer_factory=lambda: streamer)
    monkeypatch.setattr(agent, "send_streaming", fake_send_streaming)

    asyncio.run(agent.speech_loop())
    assert streamer.spoken == [
        "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?",
        "Echo: hello",
    ]

    asyncio.run(agent.speech_loop())

    assert streamer.spoken == [
        "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?",
        "Echo: hello",
        "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?",
    ]

    asyncio.run(agent.speech_loop())

    assert streamer.spoken == [
        "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?",
        "Echo: hello",
        "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?",
        "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?",
    ]
