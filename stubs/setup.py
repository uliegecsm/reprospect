import pathlib
import sys

from setuptools import setup

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

with (pathlib.Path(__file__).resolve().parent.parent / 'pyproject.toml').open('rb') as fin:
    PROJECT = tomllib.load(fin)['project']

setup(
    version=PROJECT['version'],
    author=', '.join(author['name'] for author in PROJECT['authors']),
    license_expression=PROJECT['license'],
    python_requires=PROJECT['requires-python'],
    project_urls=PROJECT['urls'],
)
