import numpy as np
import pytest
from conftest import observation
from x30_object_memory.sections import coverage
from x30_object_memory.sections import SectionGrid


def test_surface_voxels_are_quantized_bounded_and_do_not_fill_rays():
    result=coverage(np.array([[.1,.1,2.1],[.12,.1,2.1],[0,0,10.]]),[0,0,0],1.,5.)
    assert result['indices']==[[0,0,2]]
    assert result['scope']=='camera_visible_surface_returns'
    assert [0,0,0] not in result['indices']
    with pytest.raises(ValueError):coverage(np.array([[float('nan'),0,0]]),[0,0,0])


def test_producer_retains_camera_filtered_voxels_and_detection_grounding(factory):
    memory=factory()
    def add_behind_camera(manifest,parts):
        points=np.frombuffer(parts[1],'<f4').reshape(-1,3)
        behind=points.copy();behind[:,2]=-2.
        points=np.concatenate([points,behind])
        parts[1]=points.astype('<f4').tobytes()
        manifest['scans'][0]['point_count']=len(points)
    memory.accept(observation(mutate=add_behind_camera).wire)
    frame=next(iter(memory.objects()['frames'].values()))
    cells=frame['visible_voxels']['indices']
    assert cells and all(c[2]>=0 for c in cells)
    assert frame['object_boxes']=={'1':[30,30,70,70]}
    assert memory.objects()['section_grid']['voxel_size_m']==.2


def test_new_visible_voxels_keep_another_view_inside_tile_cooldown(factory):
    now=[1_000_000_000]
    memory=factory(clock=lambda:now[0],section_grid=SectionGrid('epoch1',min_new_voxels=4))
    memory.accept(observation().wire)
    now[0]=2_000_000_000
    def turn(manifest,parts):
        manifest['T_map_camera']['matrix']=[0,0,1,0,1,0,0,0,0,1,0,1,0,0,0,1]
    memory.accept(observation(1,mutate=turn).wire)
    frames=list(memory.objects()['frames'].values())
    assert len(frames)==2
    assert all(f['selection_reason']=='new_visible_voxels' for f in frames)


@pytest.fixture
def factory(factory):
    def legacy(**kwargs):
        return factory(frame_policy="sections", **kwargs)
    return legacy
