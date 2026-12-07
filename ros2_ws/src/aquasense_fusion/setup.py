from setuptools import find_packages, setup


package_name = 'aquasense_fusion'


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
    ],

    install_requires=['setuptools'],

    zip_safe=True,

    maintainer='atb',
    maintainer_email='asutoshbarik25@gmail.com',

    description='AQUASENSE multi-sensor fusion package',

    license='Apache-2.0',

    extras_require={
        'test': [
            'pytest',
        ],
    },

    entry_points={
        'console_scripts': [

            'fusion = aquasense_fusion.fusion:main',

            'dataset_logger = aquasense_fusion.dataset_logger:main',

        ],
    },
)
