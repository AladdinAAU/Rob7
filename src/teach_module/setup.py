from setuptools import find_packages, setup

package_name = 'teach_module'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Save or remove named places from odometry.',
    license='Apache-2.0',
    entry_points={'console_scripts': ['teach = teach_module.teach:main']},
)
