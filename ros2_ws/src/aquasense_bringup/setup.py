from setuptools import setup
from glob import glob
import os

package_name = 'aquasense_bringup'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),

        (
            'share/' + package_name,
            ['package.xml']
        ),

        # ROS 2 launch files
        (
            os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')
        ),

        # Configuration files
        (
            os.path.join('share', package_name, 'config'),
            glob('config/*')
        ),

        # RViz configurations
        (
            os.path.join('share', package_name, 'rviz'),
            glob('rviz/*')
        ),

        # Mission/helper scripts
        (
            os.path.join('share', package_name, 'scripts'),
            glob('scripts/*.py') + glob('scripts/*.sh')
        ),
    ],

    install_requires=['setuptools'],

    zip_safe=True,

    maintainer='atb',
    maintainer_email='asutoshbarik25@gmail.com',

    description='AQUASENSE complete mission bringup package',

    license='Apache-2.0',
)
