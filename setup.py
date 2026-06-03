"""Minimal setup.py for editable installs (pip install -e .)."""

from setuptools import setup, find_packages

setup(
    name="hetrag",
    version="0.1.0",
    packages=find_packages(include=["hetrag*"]),
    python_requires=">=3.11",
)
