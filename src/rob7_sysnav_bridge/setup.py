from glob import glob
from setuptools import setup

setup(name='rob7_sysnav_bridge', version='0.1.0', packages=['rob7_sysnav_bridge'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/rob7_sysnav_bridge']),
                  ('share/rob7_sysnav_bridge', ['package.xml']),
                  ('share/rob7_sysnav_bridge/launch', glob('launch/*.py')),
                  ('share/rob7_sysnav_bridge/config', glob('config/*.yaml'))],
      install_requires=['setuptools'], zip_safe=True,
      entry_points={'console_scripts': [
          'sysnav_input_bridge = rob7_sysnav_bridge.node:main',
          'sysnav_config_check = rob7_sysnav_bridge.configuration:main']})
