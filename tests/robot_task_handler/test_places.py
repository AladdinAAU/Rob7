import json
import pytest

from robot_task_handler import places


def test_add_replace_and_remove(tmp_path):
    map_file = tmp_path / 'map.json'
    map_file.write_text(json.dumps([{'x': 1, 'y': 2, 'name': 'Dock', 'descriptor': 'old'}]))
    places.add_place(map_file, 'Dock', 'new', 3.14159, 4.0)
    places.add_place(map_file, 'Lab', 'lab', 0.0, 1.0)
    data = json.loads(map_file.read_text())
    assert [p['name'] for p in data] == ['Dock', 'Lab']
    assert data[0] == {'x': 3.142, 'y': 4.0, 'name': 'Dock', 'descriptor': 'new'}
    assert places.remove_place(map_file, 'Dock') == 1
    assert places.remove_place(map_file, 'Dock') == 0
    assert [p['name'] for p in json.loads(map_file.read_text())] == ['Lab']


def test_units_are_explicit_for_taught_places_and_legacy_odom_is_rejected(tmp_path):
    map_file = tmp_path / 'map.json'
    map_file.write_text('[]')
    places.add_place(map_file, 'Desk', 'desk', 1.5, 2.5, units='metres')
    assert places.waypoint_units(map_file, 'Desk', 1.5, 2.5, 'pixels') == 'metres'
    with pytest.raises(ValueError, match='changed'):
        places.waypoint_units(map_file, 'Desk', 1, 2, 'pixels')
    map_file.write_text('[{"name":"Old","x":1,"y":2,"orientation":[0,0,0,1]}]')
    with pytest.raises(ValueError, match='legacy odometry'):
        places.waypoint_units(map_file, 'Old', 1, 2, 'pixels')
