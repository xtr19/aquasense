from setuptools import find_packages, setup

package_name = 'aquasense_vehicle'

setup(
    name=package_name,
    version='0.0.0',

    packages=find_packages(
        exclude=['test']
    ),

    data_files=[
        (
            'share/ament_index/resource_index/packages',
            ['resource/' + package_name]
        ),
        (
            'share/' + package_name,
            ['package.xml']
        ),
    ],

    install_requires=['setuptools'],

    zip_safe=True,

    maintainer='atb',

    maintainer_email='asutoshbarik25@gmail.com',

    description='AQUASENSE vehicle mission simulator',

    license='Apache-2.0',

    entry_points={
        'console_scripts': [
            'vehicle_simulator = aquasense_vehicle.vehicle_simulator:main',
        ],
    },
)
