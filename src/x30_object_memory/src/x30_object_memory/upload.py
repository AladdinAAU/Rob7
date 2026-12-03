"""Bounded single-client retry spool and HTTPS uploader; standard library only."""
from __future__ import annotations
import http.client
import json
import math
from pathlib import Path
import random
import threading
import time
from urllib.parse import urlsplit
import uuid
from .contract import canonical, pack, unpack
from .store import atomic_write


class Spool:
    def __init__(self, root, *, max_bytes=64*1024*1024, max_bundles=8):
        if max_bytes < 4096 or max_bundles < 1:
            raise ValueError('invalid spool bounds')
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root/'.observation-spool'
        if not marker.exists():
            if any(self.root.iterdir()):
                raise ValueError('refusing to initialize a nonempty unowned spool')
            atomic_write(marker, b'observation-spool-v1\n')
        if marker.is_symlink() or marker.read_bytes() != b'observation-spool-v1\n':
            raise ValueError('invalid spool ownership marker')
        self.max_bytes, self.max_bundles = max_bytes, max_bundles
        self.lock = threading.RLock()
        self.sending = None
        self.state_path = self.root/'session.json'
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_bytes())
            if set(self.state) != {'session_id', 'next_sequence', 'dropped'} or type(self.state['next_sequence']) is not int:
                raise ValueError('corrupt spool session')
        else:
            self.state = dict(session_id=uuid.uuid4().hex, next_sequence=0, dropped=0)
            self._save()
        for p in self.root.glob('.tmp-*'):
            if p.is_file() and not p.is_symlink():
                p.unlink()

    def _save(self):
        atomic_write(self.state_path, canonical(self.state))

    def reserve(self):
        """Sequence consumption is durable even if capture/enqueue subsequently fails."""
        with self.lock:
            seq = self.state['next_sequence']
            self.state['next_sequence'] += 1
            self._save()
            return self.state['session_id'], seq

    def _files(self):
        return sorted(self.root.glob('*.bundle'))

    def usage(self):
        return sum(p.stat().st_size for p in self.root.iterdir() if p.is_file())

    def enqueue(self, manifest, parts):
        bundle = pack(manifest, parts)
        with self.lock:
            if (manifest['session_id'] != self.state['session_id']
                    or not 0 <= manifest['sequence'] < self.state['next_sequence']):
                raise ValueError('unreserved capture identity')
            path = self.root/f"{manifest['sequence']:020d}.bundle"
            if path.exists():
                if path.read_bytes() != bundle.wire:
                    raise ValueError('spool identity conflict')
                return bundle
            if len(bundle.wire)+4096 > self.max_bytes:
                raise ValueError('bundle exceeds spool capacity')
            while len(self._files()) >= self.max_bundles or self.usage()+len(bundle.wire)+4096 > self.max_bytes:
                victims = [p for p in self._files() if p != self.sending]
                if not victims:
                    raise BlockingIOError('spool occupied by in-flight bundle')
                victims[0].unlink()
                self.state['dropped'] += 1
                self._save()
            atomic_write(path, bundle.wire)
            return bundle

    def send_one(self, send, now_ns):
        """`send(bundle)` is injectable; only a validated durable ACK deletes a bundle."""
        with self.lock:
            if self.sending is not None:
                raise BlockingIOError('one upload already in flight')
            pending = self._files()
            if not pending:
                return None
            path = pending[0]
            if path.is_symlink():
                raise ValueError('symlink spool entry')
            bundle = unpack(path.read_bytes())
            if not bundle.manifest['stamp_ns'] <= now_ns < bundle.manifest['expires_ns']:
                path.unlink()
                self.state['dropped'] += 1
                self._save()
                return {'status': 'expired'}
            self.sending = path
        try:
            ack = send(bundle)
            m = bundle.manifest
            if (not isinstance(ack, dict) or ack.get('observation_id') != bundle.observation_id
                    or ack.get('sha256') != bundle.sha256 or ack.get('map_id') != m['map_id']
                    or ack.get('map_epoch') != m['map_epoch'] or ack.get('session_id') != m['session_id']
                    or ack.get('status') not in ('accepted', 'duplicate')
                    or ack.get('processing_status') != 'applied'
                    or type(ack.get('revision')) is not int or ack['revision'] < 1):
                raise ValueError('invalid durable receipt')
            with self.lock:
                path.unlink()
            return ack
        finally:
            with self.lock:
                self.sending = None


class Uploader:
    def __init__(self, base_url, token, *, timeout_s=5.0):
        self.url = urlsplit(base_url)
        u = self.url
        if (u.scheme not in ('https', 'http') or not u.hostname or u.username or u.password
                or u.query or u.fragment or u.path not in ('', '/')
                or (u.scheme == 'http' and u.hostname not in ('127.0.0.1', 'localhost', '::1'))):
            raise ValueError('HTTPS required except loopback; no URL credentials/path')
        if not isinstance(token, str) or len(token) < 16:
            raise ValueError('explicit authentication token required')
        self.token = token
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= 60:
            raise ValueError('upload timeout must be positive and at most 60 seconds')
        self.timeout_s = float(timeout_s)
        self.failures = 0
        self.next_attempt = 0.

    def __call__(self, bundle):
        if time.monotonic() < self.next_attempt:
            raise BlockingIOError('reconnect backoff')
        cls = http.client.HTTPSConnection if self.url.scheme == 'https' else http.client.HTTPConnection
        conn = cls(self.url.hostname, self.url.port, timeout=self.timeout_s)
        deadline = time.monotonic()+self.timeout_s
        try:
            conn.putrequest('PUT', '/v1/observations/'+bundle.observation_id)
            conn.putheader('Authorization', 'Bearer '+self.token)
            conn.putheader('Content-Type', 'application/octet-stream')
            conn.putheader('Content-Length', str(len(bundle.wire)))
            conn.endheaders()
            for start in range(0, len(bundle.wire), 256*1024):
                left = deadline-time.monotonic()
                if left <= 0:
                    raise TimeoutError('upload deadline')
                if conn.sock is not None:
                    conn.sock.settimeout(left)
                conn.send(bundle.wire[start:start+256*1024])
            if conn.sock is not None:
                conn.sock.settimeout(max(.001, deadline-time.monotonic()))
            response = conn.getresponse()
            body = response.read(65537)
            if len(body) > 65536 or response.status != 200:
                raise OSError(f'upload not acknowledged (HTTP {response.status})')
            answer = json.loads(body)
            self.failures, self.next_attempt = 0, 0.
            return answer
        except Exception:
            self.failures = min(self.failures+1, 5)
            self.next_attempt = time.monotonic()+random.uniform(.5, min(8., .5*2**self.failures))
            raise
        finally:
            conn.close()
