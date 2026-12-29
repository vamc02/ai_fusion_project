from glob import glob

from setuptools import find_packages, setup

package_name = 'odometry'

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
    description='Ego-motion odometry from three sources: radar + IMU, KISS-ICP (lidar), '
                'FAST-LIO (lidar + IMU), all as nav_msgs/Odometry',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'radar_imu_node = odometry.radar_imu_node:main',
            'kiss_icp_node = odometry.kiss_icp_node:main',
            'fast_lio_adapter = odometry.fast_lio_adapter:main',
            'ego_odometry_node = odometry.average_node:main',
        ],
    },
)
