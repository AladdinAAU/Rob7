from glob import glob

from setuptools import setup

setup(
    name="rob7_bringup",
    version="0.1.0",
    packages=["rob7_bringup"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rob7_bringup"]),
        ("share/rob7_bringup", ["package.xml"]),
        ("share/rob7_bringup/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["explore_relay = rob7_bringup.explore_relay:main", "frontier_explorer = rob7_bringup.frontier_explorer:main"]},
    zip_safe=True,
    description="Single launch file for the simulator, the real robot and both AI pipelines.",
    license="Apache-2.0",
)
