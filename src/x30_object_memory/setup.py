"""ROS/colcon packaging for the same source used by the pip project."""

from setuptools import find_packages, setup

distribution = setup(
    name="x30_object_memory",
    version="0.1.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/x30_object_memory"]),
        ("share/x30_object_memory", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    entry_points={
        "console_scripts": [
            "rob7-memory = x30_object_memory.cli:main",
        ]
    },
)

# PEP 621 makes setuptools expose requires-python as SpecifierSet. Colcon's
# setup.py introspection serializes Distribution with repr/ast.literal_eval,
# which requires a string. Preserve the same constraint in both metadata views.
for owner in (distribution, getattr(distribution, "metadata", None)):
    requirement = getattr(owner, "python_requires", None)
    if requirement is not None:
        owner.python_requires = str(requirement)
