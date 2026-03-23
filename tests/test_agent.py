"""Unit tests for FoodOrderAgent response typing."""

import asyncio

from food_order.agent import FoodOrderAgent
from food_order.schemas import AgentResponse, SubmitOrderSuccess, ToolCallInfo


def test_send_returns_agent_response(monkeypatch, tmp_path):
    import food_order.agent as agent_module

    class FakeRunResult:
        output = "Order submitted! Order #ORD-12345. Estimated time: 15-20 minutes."

        @staticmethod
        def all_messages() -> list:
            return []

    async def fake_run(message, deps, message_history):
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
        return FakeRunResult()

    monkeypatch.setattr(agent_module, "_LOG_PATH", tmp_path / "conversations.jsonl")

    agent = FoodOrderAgent()
    monkeypatch.setattr(agent._agent, "run", fake_run)

    response = asyncio.run(agent.send("Yes"))

    assert isinstance(response, AgentResponse)
    assert response.message.startswith("Order submitted!")
    assert response.tool_calls[0].name == "submit_order"
    assert isinstance(response.tool_calls[0].result, SubmitOrderSuccess)
