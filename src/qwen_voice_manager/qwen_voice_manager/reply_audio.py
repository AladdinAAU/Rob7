"""Optional Piper playback in one worker; cancellation never waits for synthesis."""

from queue import Queue
import threading


class ReplyPlayer:
    def __init__(self, model_path, device=None, on_error=None, on_status=None,
                 voice_loader=None, audio=None):
        self.model_path, self.device = model_path, device
        self.on_error = on_error or (lambda message: None)
        self.on_status = on_status or (lambda status: None)
        self._voice_loader, self._audio = voice_loader, audio
        self._queue = Queue()
        self._lock = threading.Lock()
        self._generation = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, text):
        if text.strip():
            with self._lock:
                if not self._closed:
                    self._queue.put((self._generation, text))

    def cancel(self):
        with self._lock:
            self._generation += 1
            if self._audio is not None:
                try:
                    self._audio.stop()
                except Exception as exc:
                    self.on_error(f'Could not stop audio: {exc}')

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cancel()
        self._queue.put(None)
        self._thread.join(timeout=2)

    def _current(self, generation):
        return not self._closed and generation == self._generation

    def _run(self):
        voice = None
        while True:
            item = self._queue.get()
            if item is None:
                return
            generation, text = item
            if not self._current(generation):
                continue
            try:
                if voice is None:
                    loader = self._voice_loader
                    if loader is None:
                        from piper import PiperVoice
                        loader = PiperVoice.load
                    voice = loader(self.model_path)
                if self._audio is None:
                    import sounddevice
                    self._audio = sounddevice
                import numpy as np
                if not self._current(generation):
                    continue
                self.on_status('started')
                for chunk in voice.synthesize(text):
                    data = np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16)
                    data = data.reshape(-1, chunk.sample_channels)
                    with self._lock:
                        if not self._current(generation):
                            break
                        self._audio.play(data, samplerate=chunk.sample_rate, device=self.device)
                    self._audio.wait()
                self.on_status('finished' if self._current(generation) else 'cancelled')
            except Exception as exc:
                self.on_error(f'TTS unavailable ({type(exc).__name__}: {exc}); text replies remain available')
                self.on_status('error')
