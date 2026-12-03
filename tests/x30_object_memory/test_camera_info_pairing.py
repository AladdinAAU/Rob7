from types import SimpleNamespace as N

from x30_observation_client.node import camera_info_for_image


def info(sec, nanosec=0, frame='camera', width=640):
    return N(header=N(stamp=N(sec=sec, nanosec=nanosec), frame_id=frame), width=width, height=360)


def test_delayed_image_uses_previous_info_instead_of_latest_future_info():
    previous, future = info(10), info(10, 200000000)
    assert camera_info_for_image([previous, future], info(10)) is previous


def test_no_future_expired_or_wrong_calibration_pair():
    assert camera_info_for_image([info(11), info(8), info(10, frame='other'), info(10, width=320)], info(10)) is None
