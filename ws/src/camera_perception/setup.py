from glob import glob

from setuptools import find_packages, setup

package_name = "camera_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml", "README.md"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Madalina Lupacescu",
    maintainer_email="madalina.lupacescu@mail.ru",
    description="Front-camera YOLO11m detection on full-resolution frames",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "camera_player = camera_perception.camera_player_node:main",
            "yolo_detector = camera_perception.yolo_detector_node:main",
        ],
    },
)
