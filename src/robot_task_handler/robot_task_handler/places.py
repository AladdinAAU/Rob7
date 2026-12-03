"""Read and edit the places file shared with the Qwen voice manager (map.json)."""

import json
import os
import tempfile
import math
from pathlib import Path


def add_place(map_file, name, descriptor, x, y, *, units=None):
    """Add a place, replacing any existing place with the same name."""
    if not name.strip() or not descriptor.strip() or not all(math.isfinite(v) for v in (x, y)):
        raise ValueError('place name, description and finite coordinates are required')
    places = [p for p in _load(map_file) if p.get('name') != name]
    places.append({'x': round(x, 3), 'y': round(y, 3), 'name': name, 'descriptor': descriptor})
    if units is not None:
        places[-1].update(coordinate_units=units, frame_id='map')
    _save(map_file, places)


def remove_place(map_file, name):
    """Remove every place with this name; returns how many were removed."""
    places = _load(map_file)
    kept = [p for p in places if p.get('name') != name]
    if len(kept) != len(places):
        _save(map_file, kept)
    return len(places) - len(kept)


def waypoint_units(map_file, name, x, y, default):
    """Check metadata without guessing whether a legacy odometry point is a map point."""
    for place in _load(map_file):
        if place.get('name') != name:
            continue
        if place.get('x') != x or place.get('y') != y:
            raise ValueError('place changed after interpretation; submit the request again')
        if 'orientation' in place and 'coordinate_units' not in place:
            raise ValueError('legacy odometry waypoint must be re-taught in the current map frame')
        units = place.get('coordinate_units', default)
        if units not in ('pixels', 'metres') or place.get('frame_id', 'map') != 'map':
            raise ValueError('waypoint requires pixels or metres in the map frame')
        return units
    return default  # direct robot/goals clients may supply coordinates without a named entry


def _load(map_file):
    data = json.loads(Path(map_file).read_text(encoding='utf-8-sig'))
    if not isinstance(data, list) or not all(isinstance(p, dict) for p in data):
        raise ValueError('places file must be a list of objects')
    return data


def _save(map_file, places):
    path = Path(map_file)
    # Write then rename so the voice manager never reads a half-written file.
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(places, handle, indent=4, allow_nan=False)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
