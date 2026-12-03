from setuptools import setup

setup(
    name="rob7_scene_graph_viewer",
    version="0.2.0",
    packages=["rob7_scene_graph_viewer"],
    package_data={"rob7_scene_graph_viewer": ["*.html"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rob7_scene_graph_viewer"]),
        ("share/rob7_scene_graph_viewer", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    entry_points={"console_scripts": ["scene_graph_viewer = rob7_scene_graph_viewer.node:main"]},
)
