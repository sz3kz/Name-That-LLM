import pathlib

import git


def get_absolute_path(relative_path: str):
    git_repo = git.Repo(
        pathlib.Path(__file__).resolve(), search_parent_directories=True
    )
    repository_root: pathlib.Path = pathlib.Path(
        git_repo.git.rev_parse("--show-toplevel")
    )
    return repository_root / f"{relative_path}"
