"""Setup script for the package."""

import os
import setuptools

VERSION = "1.0.0"

with open("README.md", "r", encoding="utf-8") as file_object:
  LONG_DESCRIPTION = file_object.read()

if os.path.exists("requirements.txt"):
  with open("requirements.txt", "r", encoding="utf-8") as file_object:
    INSTALL_REQUIRES = file_object.read().splitlines()
else:
  INSTALL_REQUIRES = ["numpy", "scipy", "scikit-learn"]

setuptools.setup(
    name="spectralcluster",
    version=VERSION,
    author="Quan Wang",
    author_email="quanw@google.com",
    description=(
        "Spectral Clustering for Speaker Diarization and General Auto-K "
        "Clustering"
    ),
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url="https://github.com/wq2012/SpectralCluster",
    packages=setuptools.find_packages(),
    package_data={"spectralcluster": ["py.typed"]},
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    install_requires=INSTALL_REQUIRES,
)
