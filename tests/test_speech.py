"""Unit tests for the speech streamer."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from food_order.speech import SAMPLE_RATE, SpeechStreamer

# Two 8-byte (4 × int16) silent PCM chunks — must be even-length for int16.
_PCM_CHUNK = bytes(8)


class FakeTextToSpeechClient:
    def __init__(self) -> None:
        self.requests = []

    async def streaming_synthesize(self, requests):
        async for request in requests:
            self.requests.append(request)

        async def response_stream():
            yield SimpleNamespace(audio_content=_PCM_CHUNK)
            yield SimpleNamespace(audio_content=_PCM_CHUNK)

        return response_stream()


class FakeOutputStream:
    """Simulates sd.OutputStream: runs the callback in a background thread."""

    def __init__(self, *, samplerate, channels, dtype, callback):
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.stopped = False
        self._running = False
        self._thread: threading.Thread | None = None

    def stop(self) -> None:
        self.stopped = True
        self._running = False

    def __enter__(self):
        self._running = True

        def _pump() -> None:
            frames = 256
            outdata = np.zeros((frames, 1), dtype=np.int16)
            while self._running:
                self.callback(outdata, frames, None, None)
                time.sleep(0.005)

        self._thread = threading.Thread(target=_pump, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)


def test_speech_streamer_exposes_text_queue_and_audio_consumer():
    async def run_test():
        created: list[FakeOutputStream] = []

        def make_stream(**kwargs):
            inst = FakeOutputStream(**kwargs)
            created.append(inst)
            return inst

        fake_client = FakeTextToSpeechClient()
        streamer = SpeechStreamer(client=fake_client)

        await streamer.text_queue.put("hello")
        await streamer.text_queue.put("world")
        await streamer.text_queue.put(None)

        with patch("food_order.speech.sd.OutputStream", side_effect=make_stream):
            await streamer.audio_consumer()

        await asyncio.wait_for(streamer.text_queue.join(), timeout=0.1)
        return streamer, fake_client, created[0]

    streamer, fake_client, instance = asyncio.run(run_test())

    assert isinstance(streamer.text_queue, asyncio.Queue)
    assert fake_client.requests[0].streaming_config.voice.name == streamer.voice_name
    assert (
        fake_client.requests[
            0
        ].streaming_config.streaming_audio_config.audio_encoding.name
        == "PCM"
    )
    assert [request.input.text for request in fake_client.requests[1:]] == [
        "hello",
        "world",
    ]
    assert instance is not None
    assert instance.samplerate == SAMPLE_RATE
    assert instance.channels == 1
    assert instance.dtype == np.int16


def test_shutdown_stops_tts_and_skips_playback():
    """shutdown() must stop the OutputStream and skip the drain wait."""

    async def slow_synthesize(requests):
        # Drains the request stream (blocks until _request_stream finishes).
        async for _request in requests:
            pass

        async def empty_stream():
            return
            yield  # makes it an async generator

        return empty_stream()

    async def run_test():
        created: list[FakeOutputStream] = []

        def make_stream(**kwargs):
            inst = FakeOutputStream(**kwargs)
            created.append(inst)
            return inst

        fake_client = FakeTextToSpeechClient()
        fake_client.streaming_synthesize = slow_synthesize  # type: ignore[method-assign]
        streamer = SpeechStreamer(client=fake_client)

        await streamer.text_queue.put("hello")
        # Do NOT put None — shutdown() should inject it

        with patch("food_order.speech.sd.OutputStream", side_effect=make_stream):
            consumer_task = asyncio.create_task(streamer.audio_consumer())
            await asyncio.sleep(0)  # yield so audio_consumer opens the stream
            streamer.shutdown()
            await consumer_task

        return streamer, created[0]

    streamer, instance = asyncio.run(run_test())

    assert streamer._shutdown is True
    assert instance is not None
    assert instance.stopped is True  # stream.stop() was called
