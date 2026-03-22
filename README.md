# QuickBite — Food Ordering Agent

A conversational fast-food ordering assistant built with [PydanticAI](https://docs.pydantic.dev/latest/concepts/pydantic_ai/) and Google Gemini. The agent validates orders against a typed Pydantic menu schema, stages them for customer review, and submits them via a remote MCP (Model Context Protocol) server.

---

## Setup

### 1. Prerequisites

- Python 3.11+
- A [Google AI Studio](https://aistudio.google.com/apikey) API key (free tier)

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 3. Configure environment

Copy `.env` and fill in your key:

```bash
# .env
GOOGLE_API_KEY=your_key_here

# Optional — override the model (default: google:gemini-flash-latest)
# FOOD_ORDER_MODEL=google:gemini-flash-latest

# Optional — your email sent in the X-Applicant-Email header to the MCP server
# APPLICANT_EMAIL=you@example.com
```

---

## Running

### Interactive CLI

```bash
python -m food_order.main
# or via the installed script:
food-order
```

The CLI reads `.env` automatically, greets you, and loops until you type `quit`.

### Programmatic (library) entry point

```python
from dotenv import load_dotenv
load_dotenv()  # must happen before first import of food_order.agent

from food_order.agent import FoodOrderAgent

agent = FoodOrderAgent()
response = agent.send("I'd like a large classic burger with cheese and a medium cola")
print(response["message"])
# response["tool_calls"] contains a list of {name, arguments, result} dicts
```

`FoodOrderAgent` is stateful — call `.send()` repeatedly; it maintains conversation history across turns.

---

## Conversation logs

Every turn is appended to `logs/conversations.jsonl` (created automatically):

```jsonc
{
  "timestamp": "2026-03-20T14:05:32.123456+00:00",
  "user": "I'd like a large classic burger",
  "agent": "Got it! Anything else, or shall I stage your order?",
  "tool_calls": []
}
```

---

## Running tests

```bash
pytest
```

---

## Design decisions

### Stage-then-submit pattern (requirements 3 & 4)

The agent exposes two internal tools to the LLM:

| Tool | Purpose |
|---|---|
| `stage_order(order)` | Validates the full `Order` via Pydantic, stores it in `AgentDeps`, and returns a human-readable price summary. |
| `submit_order()` | Reads the staged order from `AgentDeps` and calls the remote MCP server. Raises `ModelRetry` if no order is staged. |

The system prompt explicitly forbids calling `submit_order` without first staging. `ModelRetry` acts as a hard guardrail at the Python level — even if the LLM ignores the prompt, submitting without staging is structurally impossible.

### Schema-driven validation (requirement 1)

All menu items are modelled as Pydantic `BaseModel` subclasses with `Literal` type constraints on every field (size, patty type, extras, flavors). The `Order` model uses a discriminated union (`item_id` as discriminator) so invalid items are rejected before any tool executes. Prices are computed deterministically from lookup tables in `schemas.py`.

### Add / modify / remove (requirement 2)

`stage_order` always receives the **complete** current order. The system prompt instructs the LLM to maintain the running order across turns and re-call `stage_order` after every change. This keeps the tool interface simple (one idempotent staging call) while giving the LLM full flexibility to diff and rebuild the order.

### Structured logging (requirement 5)

`_log_turn()` in `agent.py` writes a JSON line after every `send()` call, capturing the UTC timestamp, user message, agent reply, and all tool calls with their arguments and results. The log file is at `logs/conversations.jsonl` and is created on first write.

### Two entry points (requirement 6)

1. **`food_order.main`** — interactive CLI loop (`python -m food_order.main` / `food-order` script).
2. **`FoodOrderAgent`** — importable class for embedding the agent in other applications or scripts.

### MCP integration

The `submit_order` tool connects to the MCP server at runtime using `streamable_http_client` from the `mcp` package. The `X-Applicant-Email` header is set from the `APPLICANT_EMAIL` env var (defaults to `""`). The response is validated with a `TypeAdapter[SubmitOrderResult]` discriminated union before being returned to the LLM.

