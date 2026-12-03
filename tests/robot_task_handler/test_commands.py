import json

import pytest

from robot_task_handler.commands import Cancel, Goal, ManagerError, parse_command


def reach(name='Robot Cage', x=334, y=132):
    return {'action': 'reach', 'destination': {'name': name, 'x': x, 'y': y}}


def test_preserve_order_and_repeated_visits():
    tasks = [reach(), reach('Charging Station', 231, 113), reach()]
    assert parse_command(json.dumps(tasks)) == [
        Goal('Robot Cage', 334.0, 132.0),
        Goal('Charging Station', 231.0, 113.0),
        Goal('Robot Cage', 334.0, 132.0),
    ]


def test_standalone_control_messages():
    assert isinstance(parse_command('{"action":"cancel"}'), Cancel)
    assert parse_command('{"action":"error","message":"Unknown location"}') == ManagerError('Unknown location')


@pytest.mark.parametrize('command', [
    [], None, 1, reach(),
    {'action': 'cancel', 'extra': True},
    {'action': 'error', 'message': ''},
    [reach(), {'action': 'wait', 'duration_seconds': -2}],
    [reach(), {'action': 'teach'}],
    [reach(), {'action': 'cancel'}],
    [reach(), None],
    [reach(x=True)], [reach(x='334')], [reach(x=float('nan'))],
    [reach(y=float('inf'))], [reach(x=10 ** 400)], [reach(name='')],
    [{'action': 'reach', 'destinations': [reach()['destination']]}],
    [{**reach(), 'extra': 1}],
])
def test_reject_entire_invalid_sequence(command):
    with pytest.raises(ValueError):
        parse_command(json.dumps(command))


def test_reject_malformed_json():
    with pytest.raises(ValueError):
        parse_command('[invalid')


def test_mixed_tasks_preserve_execution_order():
    from robot_task_handler.commands import Teach, Wait
    tasks = parse_command(json.dumps([reach(), {'action': 'wait', 'duration_seconds': 0.25},
                          {'action': 'teach', 'name': 'Desk', 'descriptor': 'desk', 'add': True}]))
    assert [type(t) for t in tasks] == [Goal, Wait, Teach]


@pytest.mark.parametrize('value', [True, 0, -1, float('inf'), float('nan'), '2'])
def test_invalid_wait_is_rejected(value):
    with pytest.raises(ValueError):
        parse_command(json.dumps([{'action': 'wait', 'duration_seconds': value}]))


def test_scene_graph_reach_and_follow():
    from robot_task_handler.commands import Find, Follow
    assert parse_command(json.dumps([{'action': 'reach', 'target': 'the red mug'}])) == [Find('the red mug')]
    assert parse_command('{"action":"follow","enable":true}') == Follow(True)
    assert parse_command('{"action":"follow","enable":false}') == Follow(False)


@pytest.mark.parametrize('command', [
    [{'action': 'reach', 'target': 'the red mug'}, reach()],          # a graph reach cannot be mixed
    [{'action': 'reach', 'target': ''}],
    [{'action': 'reach', 'target': 'mug', 'destination': reach()['destination']}],
    {'action': 'follow'}, {'action': 'follow', 'enable': 'yes'},
    [{'action': 'follow', 'enable': True}],                           # follow is standalone only
])
def test_reject_bad_graph_reach_or_follow(command):
    with pytest.raises(ValueError):
        parse_command(json.dumps(command))
