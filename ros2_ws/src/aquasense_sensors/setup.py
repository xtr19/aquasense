import os
from glob import glob

from setuptools import find_packages, setup


package_name = 'aquasense_sensors'


setup(
    name=package_name,
    version='0.0.0',

    packages=find_packages(exclude=['test']),

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        (
            'share/' + package_name,
            ['package.xml']
        ),
        (
            os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')
        ),
    ],

    install_requires=['setuptools'],
    zip_safe=True,

    maintainer='atb',
    maintainer_email='asutoshbarik25@gmail.com',

    description='AQUASENSE multi-modal sensor simulation package',

    license='Apache-2.0',

    extras_require={
        'test': [
            'pytest',
        ],
    },

    entry_points={
        'console_scripts': [

            'magnetometer = aquasense_sensors.magnetometer:main',

            'pi_em_sensor = aquasense_sensors.pi_em_sensor:main',

            'acoustic_sensor = aquasense_sensors.acoustic_sensor:main',

        ],
    },
)
