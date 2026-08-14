#!/usr/bin/env python3
from setuptools import find_packages, setup

setup(
    name="tabv_autonomous_exploration",
    version="0.2.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
)
