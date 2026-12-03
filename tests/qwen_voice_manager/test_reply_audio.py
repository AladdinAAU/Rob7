import threading
from types import SimpleNamespace


def player_type():
    from qwen_voice_manager.reply_audio import ReplyPlayer
    return ReplyPlayer


class Audio:
    def __init__(self):
        self.played = threading.Event()
        self.release = threading.Event()
        self.samples = []

    def play(self, data, **kwargs):
        self.samples.append(data.copy())
        self.played.set()

    def wait(self):
        assert self.release.wait(3)

    def stop(self):
        self.release.set()


def test_stop_cancels_audio_and_discards_queued_replies():
    audio = Audio()
    done = threading.Event()
    statuses, spoken = [], []

    def synthesize(text):
        spoken.append(text)
        yield SimpleNamespace(audio_int16_bytes=b'\0\0' * 20, sample_channels=1, sample_rate=22050)

    def status(value):
        statuses.append(value)
        if value == 'cancelled':
            done.set()

    player = player_type()('fake.onnx', audio=audio,
                           voice_loader=lambda _: SimpleNamespace(synthesize=synthesize), on_status=status)
    try:
        player.submit('first')
        assert audio.played.wait(3)
        player.submit('stale')
        player.cancel()
        assert done.wait(3)
    finally:
        player.close()
        player.close()
    assert spoken == ['first']
    assert statuses == ['started', 'cancelled']


def test_missing_voice_reports_error_without_crashing_worker():
    failed = threading.Event()
    errors = []

    def loader(_):
        raise FileNotFoundError('missing voice')

    player = player_type()('missing.onnx', voice_loader=loader,
                           on_error=lambda message: (errors.append(message), failed.set()))
    try:
        player.submit('hello')
        assert failed.wait(3)
        assert player._thread.is_alive()
        assert 'text replies remain available' in errors[0]
    finally:
        player.close()
