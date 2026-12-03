import json
import sys
from types import SimpleNamespace

import pytest

from qwen_voice_manager import agent as agent_module, speech


def test_shared_recorder_preserves_cli_settings(monkeypatch):
    observed = {}

    def recorder(**settings):
        observed.update(settings)
        return 'recorder'

    monkeypatch.setitem(sys.modules, 'RealtimeSTT', SimpleNamespace(AudioToTextRecorder=recorder))
    assert speech.create_recorder() == 'recorder'
    assert observed['model'] == 'base.en'
    assert observed['language'] == 'en'
    assert observed['device'] == 'cpu'
    assert observed['compute_type'] == 'int8'
    assert observed['wake_words'] == 'bumblebee'
    assert observed['wakeword_backend'] == 'pvporcupine'
    assert observed['silero_sensitivity'] == 0.3
    assert observed['webrtc_sensitivity'] == 1
    assert observed['silero_deactivity_detection'] is True
    assert observed['post_speech_silence_duration'] == 0.8


def test_agent_reads_map_and_rules(tmp_path, monkeypatch):
    monkeypatch.setenv('QWEN_BASE_URL', 'http://localhost:1/v1')
    agent = agent_module.QwenAgent(map_file=tmp_path / 'map.json', rules_file=tmp_path / 'rules.txt')
    agent.map_file.write_text('[{"name":"Lab","descriptor":"lab","x":1,"y":2}]')
    agent.rules_file.write_text('{map} {actions}')
    map_data = json.loads(agent.map_file.read_text(encoding='utf-8-sig'))
    point = {key: map_data[0][key] for key in ('name', 'x', 'y')}
    expected = [{'action': 'reach', 'destination': point}]
    replies = iter(['{}', json.dumps(expected)])
    agent._complete = lambda messages: next(replies)
    try:
        assert agent.ask('go to production') == expected
        prompt = agent._system_prompt(map_data)
        assert '{map}' not in prompt and '{actions}' not in prompt
    finally:
        agent.client.close()


@pytest.mark.parametrize('use_tilde', [False, True])
def test_agent_reloads_external_map_and_rules_on_each_request(tmp_path, monkeypatch, use_tilde):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('QWEN_BASE_URL', 'http://localhost:1/v1')
    config = tmp_path / 'ros2_ws'
    config.mkdir()
    map_file = config / 'map.json'
    rules_file = config / 'rules.txt'
    agent = agent_module.QwenAgent(map_file='~/ros2_ws/map.json' if use_tilde else map_file,
                             rules_file='~/ros2_ws/rules.txt' if use_tilde else rules_file)
    prompts = []
    response = []

    def complete(messages):
        prompts.append(messages[0]['content'])
        return json.dumps(response)

    agent._complete = complete
    try:
        for index, name in enumerate(('Original place', 'Taught place')):
            point = {'name': name, 'x': index + 1, 'y': index + 2}
            map_file.write_text(json.dumps([dict(point, descriptor=name)]))
            rules_file.write_text(f'Rules revision {index}: {{map}}; {{actions}}')
            response[:] = [{'action': 'reach', 'destination': point}]
            assert agent.ask('go there') == response
            assert f'Rules revision {index}' in prompts[-1]
            assert name in prompts[-1]
        assert 'Original place' not in prompts[-1]
        assert 'Rules revision 0' not in prompts[-1]
    finally:
        agent.client.close()
