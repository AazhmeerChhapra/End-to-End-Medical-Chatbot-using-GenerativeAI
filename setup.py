from setuptools import find_packages, setup

setup(
    name="medical-chatbot",
    version="0.1.0",
    author="Aazhmeer Chhapra",
    author_email="aazhmeerchhapra@gmail.com",
    packages=find_packages(include=["src", "src.*"]),
    install_requires=[],
)
