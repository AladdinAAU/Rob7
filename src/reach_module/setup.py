from setuptools import find_packages, setup

package_name = 'reach_module'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Forward goals to the real robot move_base.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'reach_publisher = reach_module.reach_publisher:main',
        ],
    },
)
