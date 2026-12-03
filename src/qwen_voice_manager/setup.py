from setuptools import setup

package_name = 'qwen_voice_manager'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'requirements-voice.txt']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ROB7',
    maintainer_email='maintainer@example.com',
    description='Voice/text to Qwen JSON task commands.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={'console_scripts': ['voice_manager = qwen_voice_manager.node:main']},
)
