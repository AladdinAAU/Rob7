from setuptools import setup

setup(name='rob7_room_segmentation', version='0.1.0', packages=['rob7_room_segmentation'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/rob7_room_segmentation']),
                  ('share/rob7_room_segmentation', ['package.xml'])],
      install_requires=['setuptools'], zip_safe=True,
      entry_points={'console_scripts': [
          'room_segmentation = rob7_room_segmentation.node:main',
          'room_segment_offline = rob7_room_segmentation.offline:main']})
