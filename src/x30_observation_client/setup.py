from setuptools import setup

setup(name='x30_observation_client', version='0.1.0', packages=['x30_observation_client'],
      data_files=[('share/ament_index/resource_index/packages', ['resource/x30_observation_client']),
                  ('share/x30_observation_client', ['package.xml']),
                  ('share/x30_observation_client/launch', ['launch/observation.launch.py'])],
      install_requires=['setuptools', 'x30-object-memory', 'Pillow'],
      entry_points={'console_scripts': ['observation_client = x30_observation_client.node:main']})
