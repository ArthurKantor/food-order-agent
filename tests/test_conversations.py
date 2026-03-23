"""End-to-end conversation tests driven by scenario examples.

Each test replays a scripted conversation through FoodOrderAgent against the
real MCP server.  Only the submit_order tool call result is asserted: it must
carry an order ID matching ORD-<digits>.  Intermediate agent replies are
ignored.
"""

import asyncio
import re

import pytest

from food_order.agent import FoodOrderAgent
from food_order.schemas import SubmitOrderFailure, SubmitOrderSuccess, ToolCallInfo

# ── Helpers ────────────────────────────────────────────────────────────────────

ORD_PATTERN = re.compile(r"ORD-\d+")


def _find_submit_result(all_tool_calls: list[ToolCallInfo]) -> str:
    """Return the submitted order id from the submit_order tool call."""
    for tc in all_tool_calls:
        if tc.name != "submit_order":
            continue
        if isinstance(tc.result, SubmitOrderSuccess):
            return tc.result.order_id
        if isinstance(tc.result, SubmitOrderFailure):
            raise AssertionError(f"submit_order failed: {tc.result.error}")
    raise AssertionError(
        f"submit_order was never called. Tool calls seen: "
        f"{[tc.name for tc in all_tool_calls]}"
    )


async def _run_conversation(turns: list[str]) -> list[ToolCallInfo]:
    """Drive an agent through *turns*; return all tool calls from every turn."""
    agent = FoodOrderAgent()
    all_tool_calls: list[ToolCallInfo] = []
    for user_msg in turns:
        resp = await agent.send(user_msg)
        all_tool_calls.extend(resp.tool_calls)
    return all_tool_calls


# ── Tests ──────────────────────────────────────────────────────────────────────


@pytest.mark.e2e
class TestConversationScenarios:
    def test_simple_order_with_modification(self):
        """
        Example 1: single item, remove an extra, confirm.

        User: I'd like a large classic burger with cheese and bacon
        User: Actually, remove the bacon
        User: That's it
        User: Yes
        → submit_order must be called and its result must contain ORD-NNNNN
        """
        turns = [
            "I'd like a large classic burger with cheese and bacon",
            "Actually, remove the bacon",
            "That's it",
            "Yes",
        ]
        tool_calls = asyncio.run(_run_conversation(turns))
        result = _find_submit_result(tool_calls)
        assert ORD_PATTERN.search(
            result
        ), f"Expected ORD-NNNNN in submit_order result, got: {result!r}"

    def test_multiple_items_order(self):
        """
        Example 2: three items, modify one, confirm with 'Submit'.

        User: I want a medium margherita with olives, large fries with parmesan, and a cola
        User: Make the cola large
        User: Submit
        → submit_order must be called and its result must contain ORD-NNNNN
        """
        turns = [
            "I want a medium margherita with olives, large fries with parmesan, and a cola",
            "Make the cola large",
            "Submit",
        ]
        tool_calls = asyncio.run(_run_conversation(turns))
        result = _find_submit_result(tool_calls)
        assert ORD_PATTERN.search(
            result
        ), f"Expected ORD-NNNNN in submit_order result, got: {result!r}"
