# Name That LLM
Kaggle Competition

## Dependencies

* python interpreter
* `uv` python environment manager

## Setup

Download the repostory:
```sh
git clone git@github.com:sz3kz/Name-That-LLM.git
```

Enter the repository:
```sh
cd Name-That-LLM
```
or
```sh
z Name-That-LLM
```


Initialize `uv`
```sh
uv sync
```

## Usage

Download supported datasets with:
```sh
uv run name-that-llm --all
```

Interface notebooks via VSCode with:
* **jupyter** from *ms-toolsai*
* **colab** from google

Add a python package with:
```sh
uv add <specific-package-name-in-python-repository>
```

