from setuptools import setup, find_packages

package_name = 'robdata_recorder'

setup(
    name = package_name,
    version = '0.1.0',
    packages = find_packages(),
    data_files = [
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
         ('share/' + package_name, ['package.xml']),
         ('share/' + package_name + '/configs', [
             'configs/camera_spec.yaml',
             'configs/state_spec.yaml',
             'configs/action_spec.yaml',
             'configs/timebase_spec.yaml',
             'configs/episode_spec.yaml',
             'configs/frame_spec.yaml',
             'configs/storage_spec.yaml',
             'configs/qc_spec.yaml',
         ]),
    ],
    install_requires = [
        'setuptools', 
        'pyyaml', 
        'numpy', 
        'opencv-python',
        'pandas',
        'pyarrow',],
    zip_safe = True,
    maintainer = 'luze',
    maintainer_email = 'TODO@example.com',
    description = 'Robot data recorder for raw collection and LeRobot export.',
    license = 'TODO',
    # tests_require = ['pytest'],
    entry_points={
        'console_scripts': [
        'episode_marker = nodes.episode_marker:main',
        'trajectory_arbiter = nodes.trajectory_arbiter:main',
        'recorder_node = nodes.recorder_node:main',
        'export_raw_to_canonical = nodes.export_raw_to_canonical:main',
        'export_lerobot = nodes.export_canonical_to_lerobot:main',
        'qc_report = nodes.qc_report:main',
        ],  
    },
)
