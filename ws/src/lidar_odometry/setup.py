from glob import glob

from setuptools import find_packages, setup

package_name = 'lidar_odometry'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vamsi',
    maintainer_email='vamsiatkrishna@gmail.com',
    description='Lidar-only odometry (KISS-ICP) for fusion with the radar/IMU ego motion',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'lidar_odometry_node = lidar_odometry.lidar_odometry_node:main',
        ],
    },
)
