"""Exercise the real prompt/agent boundary without an endpoint or audio hardware."""
import json
from pathlib import Path

import pytest


def agent(tmp_path, replies):
    from qwen_voice_manager import agent as module
    obj = module.QwenAgent.__new__(module.QwenAgent)
    obj.map_file, obj.rules_file = tmp_path / 'map.json', tmp_path / 'rules.txt'
    obj.map_file.write_text(json.dumps([dict(name='Lab', descriptor='lab', x=1, y=2)]))
    obj.rules_file.write_text('Known locations: {map}; actions: {actions}')
    obj.retries = 1
    iterator = iter(replies)
    obj._complete = lambda messages: next(iterator)
    return obj


def test_replies_are_removed_before_command_validation(tmp_path):
    payload = [
        {'action': 'reach', 'destination': {'name': 'Lab', 'x': 1, 'y': 2}, 'reply': 'I will visit the lab.'},
        {'action': 'wait', 'duration_seconds': 0.1, 'reply': 'Then wait briefly.'},
        {'action': 'teach', 'name': 'Desk', 'descriptor': 'desk', 'add': True, 'reply': 'Then remember this spot.'},
    ]
    obj = agent(tmp_path, [json.dumps(payload)])
    commands, reply = obj.ask_with_reply('visit, wait, teach')
    assert reply == 'I will visit the lab. Then wait briefly. Then remember this spot.'
    assert [c['action'] for c in commands] == ['reach', 'wait', 'teach']
    assert all('reply' not in c for c in commands)


def test_invalid_command_cannot_be_hidden_by_a_reply(tmp_path):
    payload = [{'action': 'reach', 'destination': {'name': 'Fake', 'x': 9, 'y': 9}, 'reply': 'All good.'}]
    obj = agent(tmp_path, [json.dumps(payload)] * 2)
    commands, reply = obj.ask_with_reply('go')
    assert commands['action'] == 'error'
    assert reply != 'All good.'


@pytest.mark.parametrize('payload', [
    {'action': 'cancel', 'name': '', 'reply': 'I will stop.'},
    {'action': 'error', 'message': 'Unknown place', 'reply': 'Where should I go?'},
])
def test_standalone_reply_and_legacy_commands_api(tmp_path, payload):
    obj = agent(tmp_path, [json.dumps(payload)])
    assert obj.ask('stop') == {k: v for k, v in payload.items() if k != 'reply'}


def test_malformed_reply_retries_whole_request(tmp_path):
    bad = {'action': 'cancel', 'name': '', 'reply': ['not text']}
    good = {'action': 'cancel', 'name': '', 'reply': 'Stopping.'}
    obj = agent(tmp_path, [json.dumps(bad), json.dumps(good)])
    assert obj.ask_with_reply('stop') == ({'action': 'cancel', 'name': ''}, 'Stopping.')


def test_graph_reach_and_follow_validate():
    from qwen_voice_manager.agent import validate
    assert validate([{"action": "reach", "target": "the bathroom"}], [])
    assert validate({"action": "follow", "enable": True}, [])
    for bad in ([{"action": "reach", "target": "x"}, {"action": "wait", "duration_seconds": 1}],
                [{"action": "follow", "enable": True}], {"action": "follow", "enable": "yes"}):
        try:
            validate(bad, [])
        except ValueError:
            continue
        raise AssertionError(bad)
