import pathlib
from setuptools import find_packages, setup

HERE = pathlib.Path(__file__).parent

with (HERE / 'requirements.txt').open() as f:
    install_requires = [
        r.strip() for r in f
        if r.strip() and not r.lstrip().startswith('#')
    ]

README = HERE / 'README.md'

setup(
    name='deapsleep',
    version='2.0.0',
    packages=find_packages(include=['deapsleep*', 'utils*', 'app*']),
    python_requires='>=3.11',
    install_requires=install_requires,
    extras_require={
        'test': ['pytest', 'ruff'],
        'reference': ['minionpy', 'cma>=4.0'],
    },
    include_package_data=True,
    package_data={
        'deapsleep': [
            'experiments/configurations/*.yaml',
            'experiments/configurations/*/*.yaml',
            'experiments/configurations/*/*/*.yaml',
            'src/problems/*/*.cpp',
            'src/problems/*/input_data/*.txt',
            'src/problems/*/inputData/*.txt',
        ],
    },
    license='GNU Lesser General Public License v3 (LGPLv3)',
    description=('DeapSleep is a DEAP-based evolutionary computation toolkit '
                 'for testing dropout in genetic algorithms'),
    long_description=(README.read_text(encoding='utf-8')
                      if README.exists() else ''),
    long_description_content_type='text/markdown',
    author='D. Ganci',
    author_email='daniele.ganci@studio.unibo.it',
    url='https://github.com/dganci/deapsleep2',
    entry_points={
        'console_scripts': [
            'deapsleep-gui = app.start:main_app',
        ],
    },
    classifiers=[
    'Programming Language :: Python :: 3',
    'License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)',
    'Operating System :: OS Independent',
    ]
)