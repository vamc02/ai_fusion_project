from glob import glob

from setuptools import setup

package_name = 'preprocessing_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vamsi',
    maintainer_email='vamsiatkrishna@gmail.com',
    description='Launches lidar and radar preprocessing together',
    license='Apache-2.0',
)
