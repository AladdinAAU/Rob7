"""Shared test setup: every package under src/ is importable without colcon; ROS tests need a sourced ROS 2 shell."""
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src'
PATHS = [str(p) for p in (*SRC.iterdir(), SRC / 'x30_object_memory' / 'src')]
sys.path[:0] = PATHS
os.environ['PYTHONPATH'] = os.pathsep.join(PATHS + [os.environ.get('PYTHONPATH', '')])  # for tests that spawn nodes

import copy
import cv2
import numpy as np
import pytest
from x30_object_memory.contract import pack
from x30_object_memory.service import Memory

IDENTITY = np.eye(4).reshape(-1).tolist()
BINDING = dict(robot_id='robot', map_id='lab', map_epoch='epoch1', localization_revision='loc1',
               clock_domain='ros_sim', clock_epoch='clock1')


def observation(sequence=0, stamp_ns=None, *, session='session', points=True, mutate=None):
    t = stamp_ns or 1_000_000_000+sequence*1_000_000_000
    def tf(target, source):
        return dict(target=target, source=source, stamp_ns=t, valid_from_ns=t,
                    valid_to_ns=t, matrix=list(IDENTITY))
    m = dict(schema_version=1, **BINDING, session_id=session, sequence=sequence, stamp_ns=t,
             expires_ns=t+10_000_000_000,
             calibration=dict(id='cal', revision='rev1', frame='optical', width=100, height=100,
                              K=[80.,0,50,0,80.,50,0,0,1], D=[], distortion_model='plumb_bob',
                              valid_from_ns=0, valid_to_ns=100_000_000_000),
             rgb=dict(frame='optical',width=100,height=100,encoding='jpeg'),
             scans=[dict(id='scan',frame='lidar',start_ns=t,end_ns=t,pose_ns=t,
                         timing='declared_midpoint',point_count=81,T_camera_lidar=tf('optical','lidar'))],
             T_map_camera=tf('map','optical'))
    # A known visible plane, not an assumed physical object centre.
    xyz = np.array([[x,y,2.] for x in np.linspace(-.3,.3,9) for y in np.linspace(-.3,.3,9)], '<f4')
    if not points:
        xyz[:, 0] += 10
    image = np.zeros((100,100,3),np.uint8)
    image[30:70,30:70] = [20,30,220]
    rgb = cv2.imencode('.jpg',image)[1].tobytes()
    parts = [rgb,xyz.tobytes()]
    if mutate:
        mutate(m,parts)
    return pack(m,parts)


def detector(image):
    mask = np.zeros(image.shape[:2],bool)
    mask[30:70,30:70] = True
    return [dict(label='chair',score=.9,mask=mask)]


@pytest.fixture
def factory(tmp_path):
    def create(*, clock=lambda: 5_000_000_000, detect=detector, **kw):
        return Memory(tmp_path/'memory', detect, now_ns=clock, **BINDING, **kw)
    return create
