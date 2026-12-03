import math
import cv2
import numpy as np
import pytest
from conftest import observation
from x30_object_memory.sections import SectionGrid


@pytest.mark.parametrize('xy,expected',[
    ([0,0],[0,0]),([3,3],[1,1]),([-.001,-.001],[-1,-1]),
    ([-3,-3],[-1,-1]),([-3.000001,0],[-2,0])])
def test_stable_floor_tiles_including_negative_boundaries(xy,expected):
    grid=SectionGrid('epoch')
    assert grid.coordinates(xy).tolist()==expected
    assert grid.section(xy)==f'epoch:grid1:{expected[0]}:{expected[1]}'


def test_rotated_anchor_and_epoch_are_part_of_identity():
    grid=SectionGrid('e',tile_size_m=1,anchor_x=10,anchor_y=20,anchor_yaw=math.pi/2)
    assert grid.section([10,21])=='e:grid1:1:0'
    assert grid.section([11,20])=='e:grid1:0:-1'
    assert SectionGrid('new').section([0,0])!=SectionGrid('old').section([0,0])


def test_camera_in_A_sees_B_without_claiming_A(factory):
    grid=SectionGrid('epoch1',tile_size_m=1)
    memory=factory(section_grid=grid)
    def face_along_x(m,p):
        m['T_map_camera']['matrix']=[0,0,1,0, 1,0,0,0, 0,1,0,1, 0,0,0,1]
    memory.accept(observation(mutate=face_along_x).wire)
    state=memory.objects()
    assert state['last_camera_section_id']=='epoch1:grid1:0:0'
    assert state['last_camera_section_id'] not in state['last_observed_section_ids']
    assert state['last_observed_section_ids']
    assert all(key.split(':')[2]=='2' for key in state['last_observed_section_ids'])
    assert all(s['coverage']=='partial_measured_returns' for s in state['sections'].values())


def test_one_scene_blob_supports_many_sections_and_restarts(factory):
    memory=factory(section_grid=SectionGrid('epoch1',tile_size_m=.2))
    memory.accept(observation().wire)
    state=memory.objects()
    assert len(state['sections'])>1 and len(state['frames'])==1
    assert len(list((memory.store.root/'frames').glob('*.jpg')))==1
    frame=next(iter(state['frames'].values()))
    assert frame['observation_id']=='robot/session/0'
    assert frame['objects']==[{'id':1,'geometry_revision':1,'visual_revision':1}]
    assert {s['primary_frame_id'] for s in state['sections'].values()}==set(state['frames'])
    assert factory().objects()==state
    with pytest.raises(ValueError,match='grid changed'):
        factory(section_grid=SectionGrid('epoch1',tile_size_m=5))


def test_duplicate_and_worse_frames_do_not_replace_representative(factory):
    now=[1_000_000_000]
    memory=factory(clock=lambda:now[0])
    memory.accept(observation().wire)
    first=memory.objects()['frames']
    for seq in (1,6):
        now[0]=(seq+1)*1_000_000_000
        memory.accept(observation(seq).wire)
        if seq==1:assert memory.objects()['frames']==first
        assert {f['blob'] for f in memory.objects()['frames'].values()}=={f['blob'] for f in first.values()}
        assert len(list((memory.store.root/'frames').glob('*.jpg')))==1
    refreshed=memory.objects()['frames']
    def blur(m,p):
        p[0]=cv2.imencode('.jpg',np.zeros((100,100,3),np.uint8))[1].tobytes()
    now[0]=15_000_000_000
    memory.accept(observation(14,mutate=blur).wire)
    assert memory.objects()['frames']==refreshed


def test_unobserved_or_blank_sections_have_no_invented_frames(factory):
    def blank(m,p):
        p[0]=cv2.imencode('.jpg',np.zeros((100,100,3),np.uint8))[1].tobytes()
    memory=factory()
    memory.accept(observation(mutate=blank).wire)
    assert memory.objects()['sections']
    assert not memory.objects()['frames']
    assert all(s['primary_frame_id'] is None for s in memory.objects()['sections'].values())


def test_long_retention_eviction_clears_refs_and_bounds_recovery_blobs(factory):
    now=[1_000_000_000]
    memory=factory(clock=lambda:now[0],section_grid=SectionGrid('epoch1',tile_size_m=1),
                   max_frames=2,max_sections=20)
    for seq in range(12):
        now[0]=(seq+1)*1_000_000_000
        def translate(m,p):
            m['T_map_camera']['matrix'][3]=seq*3.
            image=cv2.imdecode(np.frombuffer(p[0],np.uint8),cv2.IMREAD_COLOR)
            image[0,0]=seq*10
            p[0]=cv2.imencode('.jpg',image)[1].tobytes()
        memory.accept(observation(seq,mutate=translate).wire)
        state=memory.objects()
        assert len(state['sections'])<=20 and len(state['frames'])<=2
        assert all(s['primary_frame_id'] is None or s['primary_frame_id'] in state['frames']
                   for s in state['sections'].values())
        assert len(list((memory.store.root/'frames').glob('*.jpg')))<=4
        assert memory.store.usage()<=memory.store.quota
    assert any(s.get('eviction_reason')=='live_frame_limit' for s in state['sections'].values())


def test_missing_scene_is_unavailable_and_failure_preserves_previous_refs(factory):
    memory=factory()
    memory.accept(observation().wire)
    before=memory.objects()
    frame=next(iter(before['frames'].values()))
    path=memory.store.root/'frames'/(frame['blob']+'.jpg')
    path.unlink()
    assert not next(iter(factory().objects()['frames'].values()))['available']
    def fail(stage):
        if stage=='before_pointer':
            raise OSError('injected')
    broken=factory(fault=fail)
    with pytest.raises(OSError):
        broken.accept(observation(1).wire)
    recovered=factory().objects()
    assert recovered['revision']==before['revision']
    assert set(recovered['frames'])==set(before['frames'])


def test_better_quality_can_replace_same_view_after_cooldown(factory):
    now=[1_000_000_000];memory=factory(clock=lambda:now[0])
    def blurry(m,p):
        image=cv2.imdecode(np.frombuffer(p[0],np.uint8),cv2.IMREAD_COLOR)
        p[0]=cv2.imencode('.jpg',cv2.GaussianBlur(image,(11,11),2))[1].tobytes()
    memory.accept(observation(mutate=blurry).wire)
    original=next(iter(memory.objects()['frames'].values()))
    now[0]=7_000_000_000
    memory.accept(observation(6).wire)
    updated=next(iter(memory.objects()['frames'].values()))
    assert updated['sharpness']>original['sharpness']*1.2
    assert updated['observation_id']=='robot/session/6'


def test_p2_snapshot_without_sections_or_captions_migrates_without_reset(factory):
    import copy
    memory=factory();memory.accept(observation().wire)
    legacy=copy.deepcopy(memory.store.state)
    for key in ('section_grid','sections','frames','last_camera_section_id','last_observed_section_ids','section_stats'):
        legacy.pop(key,None)
    for row in legacy['objects']:
        for key in ('caption','vlm_attrs','semantic_geometry_revision','semantic_history'):
            row.pop(key,None)
    memory.store.commit(legacy,{})
    reopened=factory()
    assert reopened.accept(observation().wire)['status']=='duplicate'
    reopened.accept(observation(1).wire)
    state=reopened.objects()
    assert len(state['objects'])==1 and state['objects'][0]['id']==1
    assert state['objects'][0]['n_obs']==2 and state['sections']


@pytest.fixture
def factory(factory):
    def legacy(**kwargs):
        return factory(frame_policy="sections", **kwargs)
    return legacy
