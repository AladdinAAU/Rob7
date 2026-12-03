"""Version-one bounded acquisition wire format; standard library only.

Wire: uint32 big-endian manifest length, canonical UTF-8 JSON, then ordered
binary parts (JPEG followed by packed little-endian XYZ float32 scans).
No archives, pickle, URLs, or filesystem paths are accepted from observations.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct

MAX_WIRE = 16 * 1024 * 1024
MAX_METADATA = 1024 * 1024
MAX_PIXELS = 4_000_000
MAX_POINTS = 500_000
MAX_SKEW_NS = 100_000_000
MAX_APPROXIMATION_NS = 50_000_000
MAX_TTL_NS = 10_000_000_000
IDENTIFIER = re.compile(r'[A-Za-z0-9_-]{1,80}\Z')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def integer(value, low=0, high=2**63-1):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid integer')
    return value


def identifier(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError('invalid identifier')
    return value


def keys(value, required):
    if not isinstance(value, dict) or set(value) != set(required.split()):
        raise ValueError('missing or unknown fields')


def numbers(value, count):
    if not isinstance(value, list) or len(value) != count or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in value
    ):
        raise ValueError('invalid finite numeric array')
    return value


def rigid(matrix):
    v = numbers(matrix, 16)
    if any(abs(a-b) > 1e-6 for a, b in zip(v[12:], [0, 0, 0, 1])):
        raise ValueError('invalid homogeneous transform')
    r = [v[0:3], v[4:7], v[8:11]]
    for i in range(3):
        for j in range(3):
            if abs(sum(r[i][k]*r[j][k] for k in range(3)) - (i == j)) > 1e-5:
                raise ValueError('non-rigid rotation')
    det = (r[0][0]*(r[1][1]*r[2][2]-r[1][2]*r[2][1])
           - r[0][1]*(r[1][0]*r[2][2]-r[1][2]*r[2][0])
           + r[0][2]*(r[1][0]*r[2][1]-r[1][1]*r[2][0]))
    if abs(det-1) > 1e-5:
        raise ValueError('reflection is not a pose')


def jpeg_dimensions(data):
    """Read SOF before decoding, bounding decoded allocation independently of metadata."""
    if not data.startswith(b'\xff\xd8'):
        raise ValueError('not JPEG')
    pos = 2
    while pos < len(data):
        if data[pos] != 255:
            raise ValueError('invalid JPEG marker')
        while pos < len(data) and data[pos] == 255:
            pos += 1
        if pos >= len(data):
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):
            break
        if marker == 1 or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > len(data):
            break
        length = int.from_bytes(data[pos:pos+2], 'big')
        if length < 2 or pos + length > len(data):
            break
        if marker in (0xC0, 0xC1, 0xC2):
            if length < 8:
                break
            h, w = struct.unpack('>HH', data[pos+3:pos+7])
            if not w or not h or w*h > MAX_PIXELS:
                raise ValueError('JPEG pixel limit')
            return w, h
        pos += length
    raise ValueError('missing supported JPEG dimensions')


def _transform(tf, target, source, stamp):
    keys(tf, 'target source stamp_ns valid_from_ns valid_to_ns matrix')
    if tf['target'] != target or tf['source'] != source or tf['stamp_ns'] != stamp:
        raise ValueError('transform frame/time mismatch')
    if not integer(tf['valid_from_ns']) <= stamp <= integer(tf['valid_to_ns']):
        raise ValueError('transform outside validity')
    integer(tf['stamp_ns'])
    rigid(tf['matrix'])


@dataclass(frozen=True)
class Bundle:
    manifest: dict
    parts: tuple[bytes, ...]
    wire: bytes

    @property
    def sha256(self):
        return digest(self.wire)

    @property
    def observation_id(self):
        return '/'.join(str(self.manifest[k]) for k in ('robot_id', 'session_id', 'sequence'))


def pack(manifest, parts):
    """Populate integrity descriptors, then validate the same bytes used for upload."""
    m = dict(manifest)
    m['parts'] = [{'bytes': len(p), 'sha256': digest(p)} for p in parts]
    metadata = canonical(m)
    return unpack(struct.pack('>I', len(metadata)) + metadata + b''.join(parts))


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('duplicate JSON key')
        out[key] = value
    return out


def validate_camera_manifest(m):
    """Validate acquisition metadata before archiving, without requiring LiDAR."""
    if m['schema_version'] != 1 or type(m['schema_version']) is not int:
        raise ValueError('unsupported schema')
    for name in ('robot_id', 'session_id', 'map_id', 'map_epoch', 'localization_revision', 'clock_epoch'):
        identifier(m[name])
    integer(m['sequence'])
    stamp = integer(m['stamp_ns'], 1)
    if m['clock_domain'] not in ('ros_sim', 'unix_synchronized'):
        raise ValueError('unsupported clock')
    if not stamp < integer(m['expires_ns']) <= stamp+MAX_TTL_NS:
        raise ValueError('invalid observation TTL')
    c, rgb = m['calibration'], m['rgb']
    keys(c, 'id revision frame width height K D distortion_model valid_from_ns valid_to_ns')
    for name in ('id', 'revision', 'frame'):
        identifier(c[name])
    w, h = integer(c['width'], 1, MAX_PIXELS), integer(c['height'], 1, MAX_PIXELS)
    if w*h > MAX_PIXELS or not integer(c['valid_from_ns']) <= stamp <= integer(c['valid_to_ns']):
        raise ValueError('invalid calibration dimensions/validity')
    k = numbers(c['K'], 9)
    if k[0] <= 0 or k[4] <= 0 or k[1] != 0 or k[3] != 0 or k[6:] != [0, 0, 1]:
        raise ValueError('unsupported intrinsics')
    distortion_count = {'plumb_bob': (0, 5), 'equidistant': (4,)}
    d = c['D']
    if c['distortion_model'] not in distortion_count or not isinstance(d, list) or len(d) not in distortion_count[c['distortion_model']]:
        raise ValueError('unsupported distortion')
    numbers(d, len(d))
    keys(rgb, 'frame width height encoding')
    if rgb != {'frame': c['frame'], 'width': w, 'height': h, 'encoding': 'jpeg'}:
        raise ValueError('RGB/calibration mismatch')
    _transform(m['T_map_camera'], 'map', c['frame'], stamp)


def unpack(wire):
    if not isinstance(wire, bytes) or not 4 < len(wire) <= MAX_WIRE:
        raise ValueError('bundle size limit')
    size = struct.unpack('>I', wire[:4])[0]
    if not 0 < size <= MAX_METADATA or size+4 > len(wire):
        raise ValueError('metadata size limit')
    try:
        m = json.loads(wire[4:4+size], object_pairs_hook=_unique_pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    except (UnicodeError, RecursionError) as ex:
        raise ValueError('invalid JSON') from ex
    keys(m, 'schema_version robot_id session_id sequence map_id map_epoch localization_revision '
         'clock_domain clock_epoch stamp_ns expires_ns calibration rgb scans T_map_camera parts')
    validate_camera_manifest(m)
    c, stamp = m['calibration'], m['stamp_ns']
    w, h = c['width'], c['height']
    scans = m['scans']
    if not isinstance(scans, list) or not 1 <= len(scans) <= 3:
        raise ValueError('scan count limit')
    count = 0
    for scan in scans:
        keys(scan, 'id frame start_ns end_ns pose_ns timing point_count T_camera_lidar')
        identifier(scan['id']); identifier(scan['frame'])
        start, end, pose = (integer(scan[n]) for n in ('start_ns', 'end_ns', 'pose_ns'))
        if not start <= pose <= end or max(pose-start, end-pose) > MAX_APPROXIMATION_NS:
            raise ValueError('scan midpoint approximation limit')
        if abs(pose-stamp) > MAX_SKEW_NS or scan['timing'] != 'declared_midpoint':
            raise ValueError('scan timing/skew mismatch')
        count += integer(scan['point_count'], 1, MAX_POINTS)
        _transform(scan['T_camera_lidar'], c['frame'], scan['frame'], pose)
    if count > MAX_POINTS:
        raise ValueError('total point count limit')
    descriptors = m['parts']
    if not isinstance(descriptors, list) or len(descriptors) != len(scans)+1:
        raise ValueError('part count mismatch')
    pos, parts = 4+size, []
    for i, desc in enumerate(descriptors):
        keys(desc, 'bytes sha256')
        length = integer(desc['bytes'], 1, MAX_WIRE)
        part = wire[pos:pos+length]
        if len(part) != length or digest(part) != desc['sha256']:
            raise ValueError('part digest/length mismatch')
        if i and length != scans[i-1]['point_count']*12:
            raise ValueError('XYZ layout mismatch')
        parts.append(part)
        pos += length
    if pos != len(wire) or jpeg_dimensions(parts[0]) != (w, h):
        raise ValueError('trailing bytes or JPEG dimensions mismatch')
    return Bundle(m, tuple(parts), wire)


def result_is_current(result, *, map_id, map_epoch, session_id, now_ns):
    """Only a data freshness check; this package never initiates robot motion."""
    return (result.get('map_id') == map_id and result.get('map_epoch') == map_epoch
            and result.get('session_id') == session_id
            and type(result.get('expires_ns')) is int and now_ns < result['expires_ns'])
