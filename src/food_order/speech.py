"""Streaming Google Cloud text-to-speech helpers."""

import asyncio
import logging
import queue
import threading
from collections.abc import AsyncIterator

import numpy as np
import sounddevice as sd
from google.cloud import texttospeech_v1beta1 as texttospeech

SAMPLE_RATE = 24_000  # Hz — Chirp 3 HD native sample rate for LINEAR16
log = logging.getLogger(__name__)


class SpeechStreamer:
    """Queue-driven Google Cloud TTS streamer."""

    def __init__(
        self,
        *,
        language_code: str = "en-US",
        voice_name: str = "en-US-Chirp3-HD-Pulcherrima",
        client: texttospeech.TextToSpeechAsyncClient | None = None,
    ) -> None:
        self.language_code = language_code
        self.voice_name = voice_name
        self.text_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._shutdown = False
        self._sd_stream: sd.OutputStream | None = None
        self._client = client or texttospeech.TextToSpeechAsyncClient()
        self._voice = texttospeech.VoiceSelectionParams(
            language_code=self.language_code,
            name=self.voice_name,
        )
        self._audio_config = texttospeech.StreamingAudioConfig(
            audio_encoding=texttospeech.AudioEncoding.PCM,
            sample_rate_hertz=SAMPLE_RATE,
        )
        self._streaming_config = texttospeech.StreamingSynthesizeConfig(
            voice=self._voice,
            streaming_audio_config=self._audio_config,
        )

    def _build_request(self, text: str) -> texttospeech.StreamingSynthesizeRequest:
        return texttospeech.StreamingSynthesizeRequest(
            input=texttospeech.StreamingSynthesisInput(text=text),
        )

    async def _request_stream(
        self,
    ) -> AsyncIterator[texttospeech.StreamingSynthesizeRequest]:
        yield texttospeech.StreamingSynthesizeRequest(
            streaming_config=self._streaming_config,
        )

        while True:
            text = await self.text_queue.get()
            if text is None or self._shutdown:
                self.text_queue.task_done()
                break

            log.info("Synthesizing: %s", text)
            yield self._build_request(text)
            self.text_queue.task_done()

    async def audio_consumer(self) -> None:
        """Stream TTS audio via a callback-based OutputStream.

        The OutputStream is opened before the first TTS chunk arrives so
        playback begins as soon as audio data is available, without waiting
        for the full response to be received.
        """
        self._shutdown = False
        self._sd_stream = None

        pcm_buf: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        leftover = bytearray()
        sentinel_seen = False
        done = threading.Event()

        def _callback(outdata: np.ndarray, frames: int, _time, _status) -> None:
            nonlocal leftover, sentinel_seen
            needed = frames * 2  # int16 mono → 2 bytes per frame

            while len(leftover) < needed and not sentinel_seen:
                try:
                    item = pcm_buf.get_nowait()
                    if item is None:
                        sentinel_seen = True
                        break
                    leftover.extend(item)
                except queue.Empty:
                    break

            take = min(needed, len(leftover))
            if take:
                outdata[: take // 2, 0] = np.frombuffer(
                    bytes(leftover[:take]), dtype=np.int16
                )
                del leftover[:take]
            if take < needed:
                outdata[take // 2 :, 0] = 0  # pad with silence

            if sentinel_seen and not leftover:
                done.set()

        with sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype=np.int16, callback=_callback
        ) as stream:
            self._sd_stream = stream
            try:
                log.debug("calling TTS streaming_synthesize")
                responses = await self._client.streaming_synthesize(
                    requests=self._request_stream()
                )
                async for response in responses:
                    log.debug("got audio chunk of size %d", len(response.audio_content))
                    if response.audio_content:
                        pcm_buf.put(response.audio_content)
            finally:
                log.info("Stream finished.")

            if not self._shutdown:
                pcm_buf.put(None)  # signal end of data to the callback
                await asyncio.to_thread(lambda: done.wait(timeout=30.0))

        self._sd_stream = None

    def shutdown(self) -> None:
        """Cancel ongoing TTS synthesis and abort audio playback immediately."""
        log.info("SpeechStreamer shutting down.")
        self._shutdown = True
        self.text_queue.put_nowait(None)  # unblock _request_stream
        if self._sd_stream is not None:
            self._sd_stream.stop()  # abort the callback stream


async def _demo() -> None:
    streamer = SpeechStreamer()
    for sentence in [
        "Hello, I am streaming audio directly to your speaker.",
        "I am using the high quality Chirp three HD voice.",
        "As you can hear, there is almost no delay between the text and the speech.",
        "This is because we are using raw pulse code modulation audio chunks.",
    ]:
        await streamer.text_queue.put(sentence)
    await streamer.text_queue.put(None)
    await streamer.audio_consumer()


if __name__ == "__main__":
    asyncio.run(_demo())
