from setuptools import setup

setup(
    name="perforatedai",
    # Remember to also edit setupCython
    version="4.0.2",
    packages=["perforatedai", "perforatedai.dendrite_training", "dashboard_utils"],
    package_data={"perforatedai": ["*.json"]},
    include_package_data=True,
    author="PerforatedAI",
    author_email="rorry@perforatedai.com",
    description="perforatedai baseline package",
    license="Apache 2.0",
    classifiers=[
        "Programming Language: Python :: 3",
        "License: Apache 2.0",
        "Operating System: OS Independent",
    ],
    python_requires=">=3.6",
    install_requires=[
        "torch",
        "torchvision",
        "matplotlib",
        "pandas",
        "cryptography",
        "pyyaml",
        "safetensors",
        "requests",
    ],
    # may need setuptools upgraded
)
