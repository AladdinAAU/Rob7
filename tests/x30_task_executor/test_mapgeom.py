from x30_task_executor.mapgeom import MapGeometry
import pytest


def make(tmp_path):
    (tmp_path / 'm.pgm').write_bytes(b'P5\n# comment\n40 20\n255\n' + bytes(800))
    (tmp_path / 'm.yaml').write_text('image: m.pgm\nresolution: 0.1\norigin: [-2.0, -1.0, 0]\nnegate: 0\n')
    return MapGeometry(tmp_path / 'm.yaml')


def test_size_and_corners(tmp_path):
    geom = make(tmp_path)
    assert (geom.width, geom.height) == (40, 20)
    x, y = geom.pixel_to_world(0, 19)          # bottom-left pixel is the origin cell
    assert abs(x - -1.95) < 1e-9 and abs(y - -0.95) < 1e-9
    x, y = geom.pixel_to_world(39, 0)          # top-right pixel
    assert abs(x - 1.95) < 1e-9 and abs(y - 0.95) < 1e-9


def test_roundtrip(tmp_path):
    geom = make(tmp_path)
    for px, py in [(0, 0), (13, 7), (39, 19)]:
        assert geom.world_to_pixel(*geom.pixel_to_world(px, py)) == (px, py)


def test_rotated_yaml_with_inline_comments(tmp_path):
    make(tmp_path)
    (tmp_path / 'm.yaml').write_text('image: "m.pgm" # image\nresolution: 0.1 # metres\n'
                                    'origin: [-2, -1, 1.5707963267948966]\n')
    geom = MapGeometry(tmp_path / 'm.yaml')
    assert geom.pixel_to_world(0, 19) == pytest.approx((-2.05, -.95))
    assert geom.world_to_pixel(*geom.pixel_to_world(13, 7)) == (13, 7)


def test_rejects_out_of_bounds_pixels(tmp_path):
    geom = make(tmp_path)
    for x, y in [(-1, 0), (40, 0), (0, 20), (float('nan'), 0)]:
        with pytest.raises(ValueError):
            geom.pixel_to_world(x, y)
