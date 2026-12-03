"""Convert between map-image pixels (as clicked in Map/Labeling.py) and metres in the map frame."""

from pathlib import Path
import math
import yaml


def _pgm_size(path):
    """(width, height) of a binary (P5) or ASCII (P2) PGM."""
    tokens = []
    with Path(path).open('rb') as handle:
        while len(tokens) < 3:
            line = handle.readline()
            if not line:
                raise ValueError('incomplete PGM header')
            tokens.extend(line.split(b'#')[0].split())
    if tokens[0] not in (b'P2', b'P5'):
        raise ValueError('unsupported PGM format')
    width, height = int(tokens[1]), int(tokens[2])
    if min(width, height) <= 0:
        raise ValueError('PGM dimensions must be positive')
    return width, height


class MapGeometry:
    def __init__(self, yaml_path):
        values = yaml.safe_load(Path(yaml_path).read_text())
        self.resolution = float(values['resolution'])
        origin = values['origin']
        self.origin_x, self.origin_y = float(origin[0]), float(origin[1])
        self.yaw = float(origin[2])
        if self.resolution <= 0 or not all(math.isfinite(v) for v in
                (self.resolution, self.origin_x, self.origin_y, self.yaw)):
            raise ValueError('map resolution must be positive and origin must be finite')
        image = Path(yaml_path).parent / values['image']
        if image.suffix.lower() == '.pgm':
            self.width, self.height = _pgm_size(image)
        else:
            from PIL import Image
            with Image.open(image) as handle:
                self.width, self.height = handle.size

    def pixel_to_world(self, px, py):
        # image row 0 is the top (largest y); a pixel maps to the centre of its cell
        if not (0 <= px < self.width and 0 <= py < self.height):
            raise ValueError('waypoint is outside the map image')
        x, y = (px + 0.5) * self.resolution, (self.height - py - 0.5) * self.resolution
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.origin_x + c*x - s*y, self.origin_y + s*x + c*y

    def world_to_pixel(self, x, y):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = x - self.origin_x, y - self.origin_y
        px = round((c*dx + s*dy) / self.resolution - 0.5)
        py = round(self.height - 0.5 - (-s*dx + c*dy) / self.resolution)
        self.pixel_to_world(px, py)  # reject teaches outside the selected map
        return px, py
