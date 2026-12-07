from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'aquasense_mapping'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SIH Innovator',
    maintainer_email='developer@aquasense.ocean',
    description='AQUASENSE Multi-Modal Seafloor Mapping and Anomaly Processing Pipeline for SIH 2026',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'central_mapper_node = aquasense_mapping.central_mapper_node:main',
            'simulation_driver_node = aquasense_mapping.simulation_driver_node:main',
        ],
    },
)
