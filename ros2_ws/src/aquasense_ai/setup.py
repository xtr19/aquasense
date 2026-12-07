from setuptools import find_packages, setup

import os
from glob import glob


package_name = 'aquasense_ai'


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
        (
            'lib/python3.10/site-packages/' + package_name + '/models',
            glob('models/*.joblib')
        ),
    ],

    install_requires=[
        'setuptools',
        'numpy',
        'scikit-learn',
        'joblib'
    ],

    zip_safe=True,

    maintainer='atb',
    maintainer_email='asutoshbarik25@gmail.com',

    description='AQUASENSE real-time AI anomaly detection',

    license='Apache-2.0',

    entry_points={
        'console_scripts': [
            'ai_detector = aquasense_ai.ai_detector:main',
        ],
    },
)
