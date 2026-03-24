# QuickBite — Food Ordering Agent

A conversational fast-food ordering assistant built with [PydanticAI](https://docs.pydantic.dev/latest/concepts/pydantic_ai/) and Google Gemini. The agent validates orders against a typed Pydantic menu schema, stages them for customer review, and submits them via a remote MCP (Model Context Protocol) server.

Two interaction modes are supported: a plain **text CLI** and a low-latency **speech mode** that speaks the agent's replies in real time using Google Cloud Text-to-Speech.

---

## Setup

### 1. Prerequisites

- Python 3.13+
- A [Google AI Studio](https://aistudio.google.com/apikey) API key (for the LLM)
- A Google Cloud project with the **Text-to-Speech API** enabled and a service-account key file (speech mode only)
- PortAudio (speech mode only — provides the audio device interface used by `sounddevice`)

```bash
# macOS
brew install portaudio
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 3. Configure environment

Create a `.env` file in the project root:

```bash
# .env

# Required — Google AI Studio key for the LLM
GOOGLE_API_KEY=your_key_here

# Optional — override the model (default: google:gemini-flash-latest)
# FOOD_ORDER_MODEL=google:gemini-flash-latest

# Optional — your email sent in the X-Applicant-Email header to the MCP server
# APPLICANT_EMAIL=you@example.com

# Required for speech mode — path to your GCP service-account JSON key
GOOGLE_APPLICATION_CREDENTIALS=path/to/your-gcp-key.json
```

---

## Running

### Text mode (default)

```bash
python -m food_order.main
# or via the installed entry-point script:
food-order
```

The CLI reads `.env` automatically, greets you, and loops until you type `quit`.

### Speech mode

```bash
python -m food_order.main --speech
# or:
food-order --speech
```

In speech mode the agent's replies are spoken aloud through your default audio output device. You still type your orders at the terminal prompt. Audio playback begins with the very first audio chunk returned by the TTS API — there is no wait for the full response to be synthesized first.

Pass `--speech` to switch from the text loop to the speech loop.

### Programmatic (library) entry point

```python
from dotenv import load_dotenv
load_dotenv()  # must happen before first import of food_order.agent

from food_order.agent import FoodOrderAgent

agent = FoodOrderAgent()
response = agent.send("I'd like a large classic burger with cheese and a medium cola")
print(response.message)
# response.tool_calls contains a list of {name, arguments, result} dicts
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

End-to-end tests that hit the real MCP server are excluded by default. Run them with:

```bash
pytest -m e2e
```

---

## Design decisions
The agent uses the `gemini-flash` model. I also tried and rejected:
*  `gemini-flash-lite` and `groq-llama-3.3-70b-it`:  made obvious mistakes.
*  `gemma-3-27b-it`: no tool calling

### Stage-then-submit pattern

The agent exposes two internal tools to the LLM:

| Tool | Purpose |
|---|---|
| `stage_order(order)` | Validates the full `Order` via Pydantic, stores it in `AgentDeps`, and returns a human-readable price summary. |
| `submit_order()` | Reads the staged order from `AgentDeps` and calls the remote MCP server. Raises `ModelRetry` if no order is staged. |

The system prompt explicitly forbids calling `submit_order` without first staging. `ModelRetry` acts as a hard guardrail at the Python level — even if the LLM ignores the prompt, submitting without staging is structurally impossible.

### Schema-driven validation

All menu items are modelled as Pydantic `BaseModel` subclasses with `Literal` type constraints on every field (size, patty type, extras, flavors). The `Order` model uses a discriminated union (`item_id` as discriminator) so invalid items are rejected before any tool executes. Prices are computed deterministically from lookup tables in `schemas.py`.

### Add / modify / remove

`stage_order` always receives the **complete** current order. The system prompt instructs the LLM to maintain the running order across turns and re-call `stage_order` after every change. This keeps the tool interface simple (one idempotent staging call) while giving the LLM full flexibility to diff and rebuild the order.

### Streaming architecture

`FoodOrderAgent._run_turn` always uses PydanticAI's `run_stream`. Text deltas are pushed as `PartialAgentResponse` objects into an `asyncio.Queue` as they arrive from the model; the final `AgentResponse` (with the complete message and all tool-call records) is enqueued last.

- **`send()`** drains the queue and returns only the final `AgentResponse`, blocking until it is available.
- **`send_streaming()`** exposes the queue directly so callers can act on each partial response as it arrives — used by `speech_loop` to feed text into TTS concurrently with generation.

### Structured logging

`_log_turn()` in `agent.py` writes a JSON line after every `send()` call, capturing the UTC timestamp, user message, agent reply, and all tool calls with their arguments and results. The log file is at `logs/conversations.jsonl` and is created on first write.

### Speech mode

Speech mode adds low-latency spoken output by combining two streaming pipelines:

1. **LLM streaming** — `send_streaming()` yields `PartialAgentResponse` text deltas as the model generates them.
2. **TTS streaming** — each text delta is forwarded to a `SpeechStreamer`, which sends it to the Google Cloud **Streaming Synthesize** API using a `Chirp 3 HD` voice (`en-US-Chirp3-HD-Pulcherrima` by default) and `LINEAR16` (raw 16-bit PCM) encoding at 24 kHz.

`SpeechStreamer` opens a `sounddevice.OutputStream` before the first TTS chunk arrives. A PortAudio callback pulls PCM frames from a thread-safe `queue.SimpleQueue` populated by the async TTS consumer. This means playback starts with the very first audio chunk — the agent speaks while the model is still generating text.

The TTS is interruptable - if the user enters a new prompt, the TTS and playback stops.

`SpeechStreamer.shutdown()` can be called at any time to abort both synthesis (by unblocking the TTS request stream) and playback (by stopping the `OutputStream`), enabling clean interruption between turns.

#### Speech-mode dependencies

| Package | Purpose |
|---|---|
| `google-cloud-texttospeech` | Google Cloud TTS Streaming Synthesize API |
| `google-auth` | Service-account authentication for GCP |
| `sounddevice` | Callback-based `OutputStream` for real-time PCM playback |
| `numpy` | PCM byte-to-int16 conversion in the audio callback |

The `GOOGLE_APPLICATION_CREDENTIALS` environment variable must point to a GCP service-account key file that has the **Cloud Text-to-Speech API** enabled.

### MCP integration

The `submit_order` tool connects to the MCP server at runtime using `streamable_http_client` from the `mcp` package. The `X-Applicant-Email` header is set from the `APPLICANT_EMAIL` env var (defaults to `""`). The response is validated with a `TypeAdapter[SubmitOrderResult]` discriminated union before being returned to the LLM.

### Latency
Most of the latency is from the LLM.  The text starts coming about 2 seconds after the prompt is sent.  The server-timing suggests that it's not network, but really server processing time.  The TTS API is reasonably fast, about 200ms.
