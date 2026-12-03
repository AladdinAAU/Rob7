"""Synthetic checks of the selected X30 algorithms, with no detector/model."""
import numpy as np
import pytest
from x30_perception.camera_model import CameraModel
from x30_perception.lidar_projector import ProjectorParams, project_points, lift_mask


@pytest.mark.parametrize('distortion,coefficients',[
    ('plumb_bob',[]),('plumb_bob',[-.1,.02,0,0,0]),('equidistant',[.01,0,0,0])])
def test_project_ray_roundtrip_after_intrinsics_scaling(distortion,coefficients):
    cam=CameraModel.from_camera_info(640,480,[400,0,320,0,400,240,0,0,1],coefficients,distortion)
    uv=np.array([[200,150],[320,240],[400,300]],float)
    rays=cam.rays(uv)
    recovered,valid=cam.project(rays*3)
    assert valid.all() and np.allclose(recovered,uv,atol=1e-3)
    half=cam.scaled(.5)
    recovered,valid=half.project(rays*3)
    assert valid.all() and np.allclose(recovered,uv*.5,atol=1e-3)


def test_wall_returns_behind_visible_surface_are_not_lifted():
    cam=CameraModel.from_camera_info(100,100,[80,0,50,0,80,50,0,0,1],[],'plumb_bob')
    front=np.array([[x,y,2.] for x in np.linspace(-.2,.2,7) for y in np.linspace(-.2,.2,7)])
    wall=front*2
    p=ProjectorParams()
    projected=project_points(cam,np.concatenate([front,wall]),p)
    mask=np.ones((100,100),bool)
    lifted=lift_mask(projected,mask,cam,p)
    assert not lifted.bearing_only and lifted.centroid[2]==2
    assert projected.stats['occluded']>=len(wall)
