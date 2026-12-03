from glob import glob

from setuptools import setup

setup(
    name="rob7_person_follow",
    version="0.1.0",
    packages=["rob7_person_follow"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rob7_person_follow"]),
        ("share/rob7_person_follow", ["package.xml"]),
        ("share/rob7_person_follow/launch", glob("launch/*.py")),
        ("share/rob7_person_follow/refs/FemaleVisitor", glob("refs/FemaleVisitor/*")),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["person_follow = rob7_person_follow.follow:main"]},
    zip_safe=True,
    description="Qwen3-VL picks the follow waypoint for a person shown in reference photos; the node only routes it to /robot/goals.",
    license="Apache-2.0",
)
