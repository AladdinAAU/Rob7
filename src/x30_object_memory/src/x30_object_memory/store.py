"""Single-writer immutable JSON snapshots and content-addressed crop blobs.

CURRENT publishes state and receipt together. A failed publication leaves the
old pointer intact; restart removes only recognized, unreferenced store files.
Keep this directory private and on one local filesystem. Not a multi-process DB.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import uuid
from .contract import canonical, digest

HASH = re.compile(r'[0-9a-f]{64}\Z')


def _sync_dir(path):
    if os.name == 'nt':  # Directory fsync is not available via os.open on Windows.
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, data):
    path = Path(path)
    tmp = path.with_name('.tmp-' + uuid.uuid4().hex)
    try:
        with tmp.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


class Store:
    def __init__(self, root, quota_bytes=256*1024*1024, fault=lambda stage: None):
        self.root = Path(root).resolve()
        self.quota = quota_bytes
        self.fault = fault
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root/'.object-memory-store'
        if not marker.exists():
            if any(self.root.iterdir()):
                raise ValueError('refusing to initialize a nonempty unowned store')
            atomic_write(marker, b'object-memory-v1\n')
        if marker.is_symlink() or marker.read_bytes() != b'object-memory-v1\n':
            raise ValueError('invalid store ownership marker')
        for name in ('snapshots', 'crops', 'frames'):
            p = self.root/name
            if p.is_symlink():
                raise ValueError('symlink store directory')
            p.mkdir(exist_ok=True)
        self.current = self.root/'CURRENT.json'
        self.pointer = self._pointer()
        self.state = self._load(self.pointer['current']) if self.pointer else None
        # Never silently roll state/receipts back: that could apply an ACKed input twice.
        # Previous generation is retained for explicit diagnosis/recovery only.
        self._gc()

    def _pointer(self):
        if not self.current.exists():
            # A crash before the first pointer can leave only uncommitted orphans.
            return None
        if self.current.is_symlink():
            raise ValueError('symlink pointer')
        pointer = json.loads(self.current.read_bytes())
        if set(pointer) != {'current', 'previous'}:
            raise ValueError('invalid snapshot pointer')
        for key in pointer.values():
            if key is not None and (not isinstance(key, str) or not HASH.fullmatch(key)):
                raise ValueError('invalid snapshot ID')
        if pointer['current'] is None:
            raise ValueError('missing current snapshot')
        return pointer

    def _load(self, key):
        path = self.root/'snapshots'/f'{key}.json'
        if path.is_symlink() or not path.is_file() or path.stat().st_size > self.quota:
            raise ValueError('missing/oversize snapshot')
        data = path.read_bytes()
        if digest(data) != key:
            raise ValueError('corrupt snapshot')
        state = json.loads(data)
        if state.get('schema') != 1 or not isinstance(state.get('objects'), list):
            raise ValueError('invalid snapshot schema')
        self._references(state)
        self._frame_references(state)
        return state

    @staticmethod
    def _references(state):
        refs = set()
        for obj in state['objects']:
            for view in obj.get('views', []):
                key = view['blob']
                if not isinstance(key, str) or not HASH.fullmatch(key):
                    raise ValueError('invalid crop reference')
                refs.add(key)
        return refs

    def read_crop(self, key):
        return self.read_media('crops',key)

    @staticmethod
    def _frame_references(state):
        frames = state.get('frames',{})
        if not isinstance(frames,dict) or len(frames)>128:
            raise ValueError('invalid frame index')
        refs=set()
        for frame_id,frame in frames.items():
            key=frame['blob']
            if not HASH.fullmatch(frame_id) or not isinstance(key,str) or not HASH.fullmatch(key):
                raise ValueError('invalid frame reference')
            refs.add(key)
        sections=state.get('sections',{})
        if not isinstance(sections,dict) or len(sections)>4096:
            raise ValueError('invalid section index')
        for section in sections.values():
            if section['primary_frame_id'] is not None and section['primary_frame_id'] not in frames:
                raise ValueError('dangling section reference')
        return refs

    def read_media(self, directory, key):
        if directory not in ('crops','frames'):
            raise ValueError('invalid media directory')
        if not isinstance(key, str) or not HASH.fullmatch(key):
            raise ValueError('invalid crop key')
        p = self.root/directory/f'{key}.jpg'
        if p.is_symlink() or not p.is_file() or p.stat().st_size > 16*1024*1024:
            return None
        try:
            data = p.read_bytes()
        except OSError:
            return None
        return data if digest(data) == key else None

    def usage(self):
        return sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())

    def commit(self, state, crops, frames=None):
        data = canonical(state)
        key = digest(data)
        refs = self._references(state)
        groups=[('crops',refs,crops),('frames',self._frame_references(state),frames or {})]
        for directory,keys,blobs in groups:
            for blob in keys:
                if blob in blobs:
                    if digest(blobs[blob]) != blob:
                        raise ValueError('media digest mismatch')
                elif self.read_media(directory,blob) is None:
                    # Missing media remains an explicit unavailable reference.
                    # It cannot be silently replaced by another frame/crop.
                    continue
        pointer = {'current': key, 'previous': self.pointer['current'] if self.pointer else None}
        # Count temporary JSON+pointer and every new blob before writing any data.
        added = len(data) + len(canonical(pointer)) + 4096
        added += sum(len(v) for directory,keys,blobs in groups for k,v in blobs.items()
                     if k in keys and self.read_media(directory,k) is None)
        if self.usage() + added > self.quota:
            raise ValueError('store quota reached')
        for directory,keys,blobs in groups:
            for blob in keys:
                if blob in blobs and self.read_media(directory,blob) is None:
                    atomic_write(self.root/directory/f'{blob}.jpg',blobs[blob])
        self.fault('blobs')
        path = self.root/'snapshots'/f'{key}.json'
        if not path.exists():
            atomic_write(path, data)
        self.fault('snapshot')
        self.fault('before_pointer')
        atomic_write(self.current, canonical(pointer))
        self.pointer, self.state = pointer, state
        self.fault('after_pointer')
        self._gc()

    def _gc(self):
        keep = {k for k in self.pointer.values() if k} if self.pointer else set()
        refs = set()
        frame_refs = set()
        for key in keep:
            state=self._load(key)
            refs.update(self._references(state))
            frame_refs.update(self._frame_references(state))
        archive=self.root.with_name(self.root.name+"_capture_archive")/"frames"
        if archive.is_dir():
            frame_refs.update(p.stem for p in archive.glob("*.jpg") if HASH.fullmatch(p.stem))
        for directory, suffix, live in [('snapshots', '.json', keep), ('crops', '.jpg', refs),('frames','.jpg',frame_refs)]:
            for p in (self.root/directory).iterdir():
                if p.is_symlink():
                    raise ValueError('symlink store entry')
                if p.is_file() and ((p.suffix == suffix and HASH.fullmatch(p.stem) and p.stem not in live)
                                    or p.name.startswith('.tmp-')):
                    p.unlink()
        for p in self.root.glob('.tmp-*'):
            if p.is_file() and not p.is_symlink():
                p.unlink()
