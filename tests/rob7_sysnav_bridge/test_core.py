from types import SimpleNamespace
import math
import struct
import numpy as np
import pytest
from rob7_sysnav_bridge.core import (
    decode_voxels, decode_cloud, transform_matrix, transform_points, StreamGate, stamp_ns)
from rob7_sysnav_bridge.configuration import validate


def test_all_four_nav2_bit_states_and_z15():
    # Per column z0: 00 free; 01 unknown; 10 unknown; 11 marked.
    occupied, free, counts = decode_voxels([0, 1, 1<<16, (1<<16)|1],
        (4, 1, 1), [10, -2, 3], [.2, .4, .6])
    assert counts == dict(occupied=1, free=1, unknown=2)
    np.testing.assert_allclose(occupied, [[10.7, -1.8, 3.3]])
    np.testing.assert_allclose(free, [[10.1, -1.8, 3.3]])
    occupied, free, counts = decode_voxels([0x8000FFFF], (1, 1, 16), [0,0,0], [1,1,.1])
    assert counts == dict(occupied=1, free=0, unknown=15)
    np.testing.assert_allclose(occupied, [[.5,.5,1.55]])


def test_xy_order_cell_centres_and_unused_bits():
    occupied, free, counts = decode_voxels([0xFFFFFFFF,0,0x0000FFFF,0],
        (2, 2, 1), [1,2,3], [2,4,6])
    np.testing.assert_allclose(occupied, [[2,4,6]])
    np.testing.assert_allclose(free, [[4,4,6],[4,8,6]])
    assert counts['unknown'] == 1


@pytest.mark.parametrize('columns,size,origin,res', [
    ([0], (1,1,17), [0,0,0], [1,1,1]),
    ([0], (0,1,1), [0,0,0], [1,1,1]),
    ([0], (2,1,1), [0,0,0], [1,1,1]),
    ([-1], (1,1,1), [0,0,0], [1,1,1]),
    ([1.5], (1,1,1), [0,0,0], [1,1,1]),
    ([0], (1,1,1), [float('nan'),0,0], [1,1,1]),
    ([0], (1,1,1), [0,0,0], [1,0,1]),
])
def test_invalid_voxel_input(columns, size, origin, res):
    with pytest.raises(ValueError): decode_voxels(columns, size, origin, res)


def test_limits_reject_without_decimation():
    with pytest.raises(ValueError, match='max_voxels'):
        decode_voxels([0]*4, (4,1,16), [0,0,0], [1,1,1], max_voxels=63)
    with pytest.raises(ValueError, match='max_output_points'):
        decode_voxels([0], (1,1,16), [0,0,0], [1,1,1], max_output_points=15)


def fields(names=('x','y','z','intensity'), datatype=7):
    return [dict(name=n, offset=i*4, datatype=datatype, count=1) for i,n in enumerate(names)]


def test_organized_bigendian_cloud_padding_intensity_and_nan():
    data=bytearray(2*40)
    values=[(1,2,3,7),(4,5,6,8),(7,8,9,9),(float('nan'),1,2,10)]
    for i,v in enumerate(values):struct.pack_into('>ffff',data,(i//2)*40+(i%2)*16,*v)
    points, counts=decode_cloud(data, fields(), 2,2,16,40,True)
    np.testing.assert_array_equal(points,values[:3])
    assert counts['dropped_nonfinite']==1 and counts['intensity_source']=='input'


def test_missing_intensity_and_padded_float64_xyz():
    fs=[dict(name=n,offset=i*8,datatype=8,count=1) for i,n in enumerate(['x','y','z'])]
    points, counts=decode_cloud(struct.pack('<ddd8x',1,2,3),fs,1,1,32,32,False)
    np.testing.assert_array_equal(points,[[1,2,3,0]])
    assert counts['intensity_source']=='constant_zero'


@pytest.mark.parametrize('change', ['length','row_step','missing_xyz','overlap','count','too_many'])
def test_malformed_cloud_rejected(change):
    fs=fields();data=bytes(16);row=16;limit=10
    if change=='length':data=bytes(15)
    if change=='row_step':row=12
    if change=='missing_xyz':fs=fs[1:]
    if change=='overlap':fs[1]['offset']=0
    if change=='count':fs[0]['count']=2
    if change=='too_many':limit=0
    with pytest.raises(ValueError):decode_cloud(data,fs,1,1,16,row,False,max_points=limit)


def test_rotation_translation_and_intensity_preserved():
    t=transform_matrix([10,20,30],[0,0,math.sqrt(.5),math.sqrt(.5)])
    points=transform_points(np.array([[1,0,2,99]],np.float32),t)
    np.testing.assert_allclose(points,[[10,21,32,99]])
    with pytest.raises(ValueError):transform_matrix([0,0,0],[0,0,0,0])
    with pytest.raises(ValueError):transform_matrix([0,0,0],[0,0,0,2])


def test_stamps_never_fall_back_to_latest():
    assert stamp_ns(SimpleNamespace(sec=2,nanosec=3))==2_000_000_003
    for s,n in [(0,0),(-1,0),(1,1_000_000_000)]:
        with pytest.raises(ValueError):stamp_ns(SimpleNamespace(sec=s,nanosec=n))


def test_time_gate_stale_future_out_of_order_and_clock_reset_latches():
    g=StreamGate(2,.1);g.check('a',1_000_000_000,1_100_000_000);g.commit('a',1_000_000_000)
    with pytest.raises(ValueError,match='out-of-order'):g.check('a',1_000_000_000,1_200_000_000)
    with pytest.raises(ValueError,match='stale'):g.check('b',1,4_000_000_000)
    with pytest.raises(ValueError,match='future'):g.check('b',5_000_000_000,4_000_000_000)
    with pytest.raises(ValueError,match='backwards'):g.clock(100)
    with pytest.raises(ValueError,match='backwards'):g.clock(6_000_000_000)


@pytest.mark.parametrize('values',[
    {'input_mode':'octomap'}, {'voxel_durability':'unknown'}, {'tf_wait_s':float('nan')},
    {'queue_size':0}, {'max_output_points':False}, {'tf_cache_s':1.},
    {'target_frame':'/map'}, {'base_frame':'map'}, {'voxel_topic':''}, {'misspelled_topic':'/foo'},
])
def test_invalid_configuration(values):
    with pytest.raises(ValueError):validate(values)


def test_profiles_have_known_parameters_and_real_clock():
    from pathlib import Path
    import yaml
    folder=Path(__file__).resolve().parents[2] / 'src' / 'rob7_sysnav_bridge'/'config'
    for p in folder.glob('*.yaml'):
        cfg=yaml.safe_load(p.read_text())['sysnav_input_bridge']['ros__parameters']
        sim=cfg.pop('use_sim_time')
        validate(cfg)
        assert sim == (p.name=='sim.yaml')


@pytest.mark.parametrize('contents',[
    'wrong_node: {ros__parameters: {use_sim_time: false}}',
    'sysnav_input_bridge: {ros__parameters: {}}',
    'sysnav_input_bridge: {ros__parameters: {use_sim_time: "false"}}',
    'sysnav_input_bridge: {ros__parameters: {use_sim_time: false, voxle_topic: /bad}}',
    'sysnav_input_bridge: {ros__parameters: {use_sim_time: false, occupied_topic: /same, free_topic: /same}}',
])
def test_bad_profile_fails_before_ros_startup(tmp_path,contents):
    from rob7_sysnav_bridge.configuration import load_profile
    p=tmp_path/'robot.yaml';p.write_text(contents)
    with pytest.raises(ValueError):load_profile(p)


def test_profile_clock_is_used_without_a_launch_override():
    from pathlib import Path
    from rob7_sysnav_bridge.configuration import load_profile
    p=Path(__file__).resolve().parents[2] / 'src' / 'rob7_sysnav_bridge'/'config'
    assert load_profile(p/'real.yaml')['use_sim_time'] is False
    assert load_profile(p/'sim.yaml')['use_sim_time'] is True
