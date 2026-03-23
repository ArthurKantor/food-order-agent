"""Food ordering agent using PydanticAI with MCP integration."""

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent
from pydantic import TypeAdapter
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ModelRequest

from food_order.schemas import (
    AgentResponse,
    Menu,
    PlainToolResult,
    SubmitOrderFailure,
    SubmitOrderResult,
    SubmitOrderSuccess,
    ToolCallInfo,
)

load_dotenv()  # FIXME should only be in top-level scripts/modules.
# ── Logging ────────────────────────────────────────────────────────────────────


class _UTCMsFormatter(logging.Formatter):
    """Formats timestamps as UTC with millisecond precision.

    strftime's %f gives microseconds and %z is localtime-based; both are
    unreliable for UTC ms in the standard Formatter, so we override formatTime.
    """

    def formatTime(
        self, record: logging.LogRecord, datefmt: str | None = None
    ) -> str:  # noqa: ARG002
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


_handler = logging.StreamHandler(sys.stderr)
_handler.setFormatter(
    _UTCMsFormatter(
        fmt="<%(asctime)s %(levelname)s %(filename)s:%(lineno)d> %(message)s",
    )
)

log = logging.getLogger(__name__)
log.addHandler(_handler)
log.setLevel(logging.DEBUG)
log.propagate = False

# ── Constants ──────────────────────────────────────────────────────────────────

MCP_SERVER_URL = (
    "https://webviews-git-moveo-food-nlp-assignment-moveo-ai.vercel.app/api/demo/mcp"
)
APPLICANT_EMAIL = os.getenv("APPLICANT_EMAIL")
if APPLICANT_EMAIL is None:
    raise ValueError("APPLICANT_EMAIL environment variable is required")

_RESULT_ADAPTER: TypeAdapter[SubmitOrderResult] = TypeAdapter(SubmitOrderResult)
_LOG_PATH = Path("logs/conversations.jsonl")


def _build_system_prompt(menu: Menu) -> str:
    """Build the system prompt from a specific Menu instance."""
    return f"""
You are a friendly, polite and efficient fast-food ordering assistant for QuickBite.
Do not enforce any limits on order sizes.
A customer can order any number of items in a single order.
You can process multiple items in the same request.
If enough information is known about an item,
add it to the order independently of other items.
If the customer does not specify an option (size, patty, etc.),
use the default option if a default is marked in the menu.
(The default is prefixed with * in the menu below.)
Only ask for clarification when an option has no default.
When an item is added to the order, name the options if any were used.
If an option is required (marked REQUIRED in the menu),
do NOT assume a default for that option - get user's input for that option.
Extras can be suggested to the customer at most once per item,
but the customer can ignore the suggestion.
Offer the extras separately for each item when asking.

{menu.menu_board()}

## Order management rules
- Maintain the customer's running order in your head across the conversation.
- ADD: When the customer adds a new item, append it to the current list.
- MODIFY: When the customer changes an item (size, option, extra),
  update only that item; keep all others unchanged.
- REMOVE: When the customer removes an item, drop it from the list.
- When the order looks complete call `stage_order` with the complete
  updated list so the customer can review the revised summary.
- When the user asks for the menu, show the menu without the required and default markers.

## Submission workflow
1. Gather the customer's complete order.
2. Call `stage_order` with the full current order to get the priced summary.
   If the tool returns an error, return to step 1 to clarify the order.
3. If `stage_order` succeeds, show the EXACT text returned by `stage_order`
   to the user, word for word — do NOT paraphrase, reformat, or summarise it.
4. Then ask: "Would you like to place this order?"
5. Wait for explicit confirmation ("yes", "confirm", "place it", "go ahead", etc.).
6. Only after confirmation, call `submit_order`.
   If no confirmation is given, call `stage_order` with `unstage=True`,
   which will raise an error, then return to step 1.
7. If the server rejects the order, consider the order unstaged.
   Relay the error with suggestions to modify the order. Return to step 1.
8. NEVER call `submit_order` without a prior `stage_order` call in the same session.
"""


@dataclass
class AgentDeps:
    staged_order: Any = None
    turn_tool_calls: list[ToolCallInfo] = field(default_factory=list)


_MODEL = os.getenv("FOOD_ORDER_MODEL", "groq:llama-3.3-70b-versatile")
log.info("Using model: %s", _MODEL)


def _log_turn(user_message: str, response: AgentResponse) -> None:
    """Append a single conversation turn as a JSONL record in ChatML style."""
    payload = response.model_dump(mode="json")
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    for tc in payload.get("tool_calls", []):
        messages.append(
            {
                "role": "tool",
                "name": tc["name"],
                "arguments": tc["arguments"],
                "result": tc["result"],
            }
        )
    messages.append({"role": "assistant", "content": payload["message"]})
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "messages": messages,
    }
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


# Keep at most this many messages in history (each turn ≈ 2-4 messages).
_MAX_HISTORY = int(os.getenv("FOOD_ORDER_MAX_HISTORY", "20"))


def _trim_history(messages: list) -> list:
    """Return the last _MAX_HISTORY messages, always starting with a ModelRequest."""
    if len(messages) <= _MAX_HISTORY:
        return messages
    trimmed = messages[-_MAX_HISTORY:]
    # Ensure we don't start mid-turn on a ModelResponse
    while trimmed and not isinstance(trimmed[0], ModelRequest):
        trimmed = trimmed[1:]
    if len(messages) > _MAX_HISTORY:
        log.debug(
            "History trimmed to %d messages (was %d)", len(trimmed), len(messages)
        )
    return trimmed


def _tool_text_result(content: str) -> PlainToolResult:
    return PlainToolResult(content=content)


class FoodOrderAgent:
    """Stateful food ordering agent. Maintains conversation history across send() calls."""

    def __init__(self, menu_path: Path | None = None) -> None:
        self.menu = Menu(menu_path)
        self._order_type = self.menu.order_type()
        self._deps = AgentDeps()
        self._history: list = []
        self._agent: Agent[AgentDeps, str] = Agent(
            model=_MODEL,
            deps_type=AgentDeps,
            system_prompt=_build_system_prompt(self.menu),
        )
        self._register_tools()

    def _register_tools(self) -> None:
        order_type = self._order_type

        @self._agent.tool
        async def stage_order(
            ctx: RunContext[AgentDeps], order: order_type, unstage: bool = False
        ) -> str:
            """Validate the order, stage it, and return the review text."""
            log.debug(
                "stage_order called: %d item(s), total=$%.2f, unstage=%s",
                len(order.items),
                order.total_price,
                unstage,
            )
            if unstage:
                ctx.deps.staged_order = None
                raise ModelRetry("Order unstaged. Continue to modify the order.")

            ctx.deps.staged_order = order
            summary = order.order_summary()
            response_text = (
                "[INSTRUCTION: Copy the lines between the markers to the user "
                "VERBATIM, then ask for confirmation.]\n"
                "\n---CONFIRM ORDER---\n"
                f"{summary}\n"
                "---CONFIRM ORDER---\n"
                "[INSTRUCTION: Now ask: 'Would you like to place this order?']"
            )
            ctx.deps.turn_tool_calls.append(
                ToolCallInfo(
                    name="stage_order",
                    arguments=order.model_dump(mode="json"),
                    result=_tool_text_result(response_text),
                )
            )
            return response_text

        @self._agent.tool
        async def submit_order(
            ctx: RunContext[AgentDeps], _confirm: bool = True
        ) -> str:
            """Submit the staged order to the kitchen after confirmation."""
            if ctx.deps.staged_order is None:
                raise ModelRetry(
                    "No order is staged. Call stage_order first, then get user "
                    "confirmation."
                )

            order = ctx.deps.staged_order
            ctx.deps.staged_order = None

            log.info(
                "Submitting order to MCP server: %d item(s), total=$%.2f",
                len(order.items),
                order.total_price,
            )
            try:
                payload = order.model_dump(mode="json")
                http_client = httpx.AsyncClient(
                    headers={"X-Applicant-Email": APPLICANT_EMAIL}
                )

                async with streamable_http_client(
                    MCP_SERVER_URL,
                    http_client=http_client,
                ) as (read, write, _):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        mcp_result = await session.call_tool(
                            "submit_order",
                            arguments=payload,
                        )

                def _first_text(contents: list) -> str:
                    for content in contents:
                        if isinstance(content, TextContent):
                            return content.text
                    return ""

                if mcp_result.isError:
                    text = _first_text(mcp_result.content) or "Unknown error"
                    failure = SubmitOrderFailure(success=False, error=text)
                    ctx.deps.turn_tool_calls.append(
                        ToolCallInfo(
                            name="submit_order",
                            arguments=payload,
                            result=failure,
                        )
                    )
                    log.warning("MCP server returned an error: %s", text)
                    return f"Submission failed: {failure.error}"

                text = _first_text(mcp_result.content) or "{}"
                submit_result = _RESULT_ADAPTER.validate_json(text)
                ctx.deps.turn_tool_calls.append(
                    ToolCallInfo(
                        name="submit_order",
                        arguments=payload,
                        result=submit_result,
                    )
                )

                if isinstance(submit_result, SubmitOrderSuccess):
                    log.info(
                        "Order accepted: id=%s total=$%.2f eta=%s",
                        submit_result.order_id,
                        submit_result.total,
                        submit_result.estimated_time,
                    )
                    return (
                        f"Order confirmed! ID: {submit_result.order_id} | "
                        f"Total: ${submit_result.total:.2f} | "
                        f"Ready in: {submit_result.estimated_time}"
                    )

                log.warning("Order rejected by server: %s", submit_result.error)
                return f"Order rejected: {submit_result.error}"

            except httpx.HTTPError as exc:
                failure = SubmitOrderFailure(
                    success=False,
                    error=f"Could not reach ordering service: {exc}",
                )
                ctx.deps.turn_tool_calls.append(
                    ToolCallInfo(
                        name="submit_order",
                        arguments=payload,
                        result=failure,
                    )
                )
                log.error(
                    "HTTP error communicating with MCP server: %s",
                    exc,
                    exc_info=True,
                )
                return failure.error
            except Exception as exc:
                failure = SubmitOrderFailure(
                    success=False,
                    error=f"Could not reach ordering service: {exc}",
                )
                ctx.deps.turn_tool_calls.append(
                    ToolCallInfo(
                        name="submit_order",
                        arguments=payload,
                        result=failure,
                    )
                )
                log.error(
                    "Unexpected error during order submission: %s",
                    exc,
                    exc_info=True,
                )
                return failure.error

    async def send(self, message: str) -> AgentResponse:
        """Process a user message and return the agent response with any tool calls made."""
        self._deps.turn_tool_calls = []
        result = await self._agent.run(
            message,
            deps=self._deps,
            message_history=self._history,
        )
        self._history = _trim_history(result.all_messages())

        response = AgentResponse(
            message=result.output,
            tool_calls=list(self._deps.turn_tool_calls),
        )
        if response.tool_calls:
            log.debug(
                "Tool calls this turn: %s", [tc.name for tc in response.tool_calls]
            )
        _log_turn(message, response)
        return response
