from glob import glob

from setuptools import setup

setup(
    name="rob7_scene_graph",
    version="0.2.0",
    packages=["rob7_scene_graph"],
    package_data={"rob7_scene_graph": ["rules/*.txt"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rob7_scene_graph"]),
        ("share/rob7_scene_graph", ["package.xml"]),
        ("share/rob7_scene_graph/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    entry_points={
        "console_scripts": [
            "scene_graph = rob7_scene_graph.node:main",
            "scene_graph_navigator = rob7_scene_graph.navigator:main",
            "scene_graph_check = rob7_scene_graph.audit:main",
            "scene_graph_enrich = rob7_scene_graph.enrich_cli:main",
            "scene_graph_task = rob7_scene_graph.task_cli:main",
        ]
    },
)
