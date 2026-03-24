"""Food ordering agent using PydanticAI with MCP integration."""

import asyncio
import json
import logging
import os
import sys
from collections.abc import Callable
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
    PartialAgentResponse,
    PlainToolResult,
    SubmitOrderFailure,
    SubmitOrderResult,
    SubmitOrderSuccess,
    ToolCallInfo,
)
from food_order.speech import SpeechStreamer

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

logging.basicConfig(level=logging.DEBUG, handlers=[_handler])

log = logging.getLogger(__name__)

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
4. Then ask: "Would you like to place this order?"  Do not ask any other questions or make other statements.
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

    def __init__(
        self,
        menu_path: Path | None = None,
        speech_streamer_factory: Callable[[], SpeechStreamer] | None = None,
    ) -> None:
        self.menu = Menu(menu_path)
        self._intro = "Welcome to QuickBite.  My name is Pat.  I will be your order taker today.  How can I help you?"
        self._order_type = self.menu.order_type()
        self._deps = AgentDeps()
        self._history: list = []
        self._streaming_tasks: set[asyncio.Task[None]] = set()
        self._speech_streamer_factory = speech_streamer_factory or SpeechStreamer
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
                "[INSTRUCTION: Copy the lines after the ---CONFIRM ORDER--- marker to the user "
                "VERBATIM, then ask for confirmation.]\n"
                "\n---CONFIRM ORDER---\n"
                f"{summary}\n"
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

    async def _run_turn(
        self,
        message: str,
        partial_out: "asyncio.Queue[PartialAgentResponse | None]",
    ) -> None:
        """Process a single completed user message, streaming all output to *partial_out*.

        Emits zero or more ``PartialAgentResponse`` text deltas as they arrive,
        then places a final ``AgentResponse`` (a ``PartialAgentResponse`` subclass
        carrying the complete text and tool calls) on the queue.  Returns ``None``.
        """
        self._deps.turn_tool_calls = []

        prev_len = 0
        full_text = ""
        async with self._agent.run_stream(
            message,
            deps=self._deps,
            message_history=self._history,
        ) as stream:
            async for text in stream.stream_text(delta=False):
                delta = text[prev_len:]
                prev_len = len(text)
                if delta:
                    await partial_out.put(PartialAgentResponse(message=delta))
                    # log.debug("Partial LLM response: %s", delta)
                full_text = text  # delta=False yields cumulative text; last value is the full output
        self._history = _trim_history(stream.all_messages())

        response = AgentResponse(
            message=full_text,
            tool_calls=list(self._deps.turn_tool_calls),
        )
        if response.tool_calls:
            log.debug(
                "Tool calls this turn: %s", [tc.name for tc in response.tool_calls]
            )
        _log_turn(message, response)
        await partial_out.put(response)

    def send_streaming(
        self, text_queue: asyncio.Queue[str | None]
    ) -> "asyncio.Queue[PartialAgentResponse | None]":
        """Stream text chunks in, emitting partial and final responses per message.

        As the LLM generates tokens, ``PartialAgentResponse`` items (text deltas)
        are placed on the returned queue immediately.  When a full message is
        complete, the corresponding ``AgentResponse`` (a ``PartialAgentResponse``
        subclass carrying tool calls) is placed on the queue.  A final ``None``
        sentinel signals that all input has been processed.

        Input chunking rules:
        - newline ``\\n`` in the input signals the end of one user message
        - ``None`` on *text_queue* ends the stream (last buffered text is flushed)
        """

        response_queue: asyncio.Queue[PartialAgentResponse | None] = asyncio.Queue()

        async def _consume_stream() -> None:
            buffer = ""
            try:
                while True:
                    chunk = await text_queue.get()
                    try:
                        if chunk is None:
                            final_message = buffer.strip()
                            if final_message:
                                await self._run_turn(final_message, response_queue)
                            await response_queue.put(None)
                            return

                        buffer += chunk
                        while "\n" in buffer:
                            message, buffer = buffer.split("\n", 1)
                            message = message.strip()
                            if not message:
                                continue
                            await self._run_turn(message, response_queue)
                    finally:
                        text_queue.task_done()
            except Exception:
                log.exception("send_streaming failed")
                await response_queue.put(None)

        task = asyncio.create_task(_consume_stream())
        self._streaming_tasks.add(task)
        task.add_done_callback(self._streaming_tasks.discard)
        return response_queue

    async def _send(self, message: str) -> AgentResponse:
        """Process a user message and return the agent response with any tool calls made."""
        q: asyncio.Queue[PartialAgentResponse | None] = asyncio.Queue()
        await self._run_turn(message, q)
        while True:
            item = await q.get()
            if isinstance(item, AgentResponse):
                return item

    def send(self, message: str) -> AgentResponse:
        """Synchronous wrapper around ``_send``."""
        return asyncio.run(self._send(message))

    async def text_loop(self) -> None:
        """Interactive CLI loop: read user input, send to agent, print response."""
        print("🍔  QuickBite Ordering Agent")
        print("Type your order below, or 'quit' to exit.\n")

        while True:
            try:
                user_input = (await asyncio.to_thread(input, "User: ")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                sys.exit(0)

            if not user_input:
                continue

            if user_input.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break

            response = await self._send(user_input)
            print(f"\nAgent: {response.message}\n")

    async def speech_loop(self) -> None:
        """Interactive CLI loop with spoken responses via ``SpeechStreamer``.

        ``send_streaming`` is used so that ``PartialAgentResponse`` text deltas
        flow into the TTS engine as they arrive, and the audio consumer plays
        them concurrently.  The ``AgentResponse`` (with full text and tool
        calls) is emitted after each turn and used to print the final reply.
        """

        print("🍔  " + self._intro)
        streamer = self._speech_streamer_factory()
        await streamer.text_queue.put(self._intro)
        await streamer.text_queue.put(None)
        consumer_task = asyncio.create_task(streamer.audio_consumer())

        while True:
            try:
                user_input = (await asyncio.to_thread(input, "User: ")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue

            if user_input.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break

            streamer.shutdown()
            consumer_task.cancel()

            text_in: asyncio.Queue[str | None] = asyncio.Queue()
            await text_in.put(user_input)
            await text_in.put(None)

            response_out = self.send_streaming(text_in)
            streamer = self._speech_streamer_factory()
            consumer_task = asyncio.create_task(streamer.audio_consumer())

            full_response: AgentResponse | None = None
            while True:
                item = await response_out.get()
                response_out.task_done()
                if item is None:
                    break
                if isinstance(item, AgentResponse):
                    full_response = item
                    await streamer.text_queue.put(None)  # signal end of TTS turn
                else:
                    await streamer.text_queue.put(item.message)
                    # log.debugo(f"TTS in: {item.message}")

            if full_response:
                print(f"\nAgent: {full_response.message}\n")
