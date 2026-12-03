import copy
import struct
import pytest
from conftest import observation, IDENTITY
from x30_object_memory.contract import unpack, pack, canonical, result_is_current, MAX_WIRE


def test_binary_integrity_and_dimensions():
    b = observation()
    assert unpack(b.wire).sha256 == b.sha256
    for wire in (b.wire[:-1], b.wire+b'x', b.wire[:-1]+b'\xff', b'\0'*4,
                 struct.pack('>I',2**25)+b.wire[4:]):
        with pytest.raises(ValueError):
            unpack(wire)


@pytest.mark.parametrize('change', [
    lambda m: m.update(sequence=True),
    lambda m: m.update(map_epoch='../elsewhere'),
    lambda m: m.update(expires_ns=m['stamp_ns']),
    lambda m: m.update(clock_domain='unknown'),
    lambda m: m['calibration'].update(width=100000),
    lambda m: m['calibration'].update(valid_to_ns=0),
    lambda m: m['calibration'].update(D=[1]),
    lambda m: m['T_map_camera'].update(source='odom'),
    lambda m: m['T_map_camera'].update(stamp_ns=0),
    lambda m: m['T_map_camera'].update(valid_to_ns=0),
    lambda m: m['T_map_camera']['matrix'].__setitem__(0,-1),
    lambda m: m['scans'][0].update(pose_ns=m['stamp_ns']+200000000),
    lambda m: m['scans'][0].update(start_ns=0),
    lambda m: m['scans'][0].update(point_count=1),
    lambda m: m.update(unexpected='value'),
])
def test_reject_invalid_acquisition(change):
    with pytest.raises(ValueError):
        observation(mutate=lambda m,p:change(m))


def test_wrong_clock_epoch_and_expiry_do_not_make_result_current():
    result=dict(map_id='lab',map_epoch='epoch',session_id='s',expires_ns=100)
    assert result_is_current(result,map_id='lab',map_epoch='epoch',session_id='s',now_ns=99)
    for overrides in ({'now_ns':100},{'map_epoch':'new'},{'session_id':'new'}):
        args=dict(map_id='lab',map_epoch='epoch',session_id='s',now_ns=99)
        args.update(overrides)
        assert not result_is_current(result,**args)
