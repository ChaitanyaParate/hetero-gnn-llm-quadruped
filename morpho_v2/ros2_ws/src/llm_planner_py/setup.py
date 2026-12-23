from setuptools import find_packages, setup

package_name = "llm_planner_py"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Chaitanya Parate",
    maintainer_email="paratechaitanya5@gmail.com",
    description="Local Ollama qwen2.5:3b intent planner for Morpho-V2 goal-free HLC",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "llm_planner_node = llm_planner_py.llm_planner_node:main",
            "llm_cli = llm_planner_py.llm_cli:main",
            "map_recorder = llm_planner_py.map_recorder:main",
        ],
    },
)
