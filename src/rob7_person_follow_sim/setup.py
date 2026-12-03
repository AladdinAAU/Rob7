from glob import glob

from setuptools import setup

setup(
    name="rob7_person_follow_sim",
    version="0.1.0",
    packages=["rob7_person_follow_sim"],
    package_data={"rob7_person_follow_sim": ["playground.html"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rob7_person_follow_sim"]),
        ("share/rob7_person_follow_sim", ["package.xml"]),
        ("share/rob7_person_follow_sim/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["person_mover = rob7_person_follow_sim.person_mover:main", "playground = rob7_person_follow_sim.playground:main"]},
    zip_safe=True,
    description="Simulation-only test bench for rob7_person_follow: a controllable person in Gazebo and a web page to watch and steer it. Not for the robot.",
    license="Apache-2.0",
)
