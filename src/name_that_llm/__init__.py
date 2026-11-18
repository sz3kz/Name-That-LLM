"""
name_that_llm.__init__
======================

Downloaders for the datasets bootstrapped in
``exploratory_data_analysis.Datasets``.

``Datasets.py`` bootstraps two raw sources, both resolved against the repo-root
``data/`` directory (via ``config.get_absolute_path``):

    * the **official** Name-That-LLM competition files
          -> ``data/name-that-llm/``            (consumed by ``OfficialTrainingDataset``,
                                                 which reads ``train.csv``)
    * the **external response corpus**
          -> ``data/name-that-llm-response-corpus/``   (consumed by ``ResponseCorpusDataset``,
                                                 which reads the ``*_wide.parquet`` views)
    * the **external open pool**
          -> ``data/name-that-llm-open-pool/``   (consumed by ``OpenPoolDataset``,
                                                 which reads ``ntl_open_pool.parquet``)
    * the **extra GPT proxy passages**
          -> ``data/ntl-gpt-proxy-passages/``   (consumed by ``GptProxyPassagesDataset``,
                                                 which reads ``ntl_gpt_proxy_passages.csv``)
    * the **extra API passages**
          -> ``data/ntl-extra-api-passages/``   (consumed by ``NtlExtraApiPassagesDataset``,
                                                which reads ``ntl_extra_passages_claude.csv``)
    * the **extended Name-That-LLM dataset**
          -> ``data/name-that-llm-extended/``   (consumed by ``ExtendedNameThatLlmDataset``,
                                                 which reads ``passages_clean.csv``)

This module fetches both from Kaggle by spawning the ``kaggle`` CLI **as a
subprocess** (``subprocess.run([... , "kaggle", ...])``) and then decompressing
(``zipfile``) the returned archives into the exact locations ``Datasets.py``
expects. After a successful ``download_all()`` a notebook can go straight to
``Configurations().dataset.expose()`` with no further moving of files.

Kaggle subcommands wrapped here
-------------------------------
    kaggle competitions download -c name-that-llm
    kaggle datasets download olegzholobov/name-that-llm-response-corpus
    kaggle datasets download crtproduction/name-that-llm-open-pool
    kaggle datasets download kaplinskiy/ntl-gpt-proxy-passages
    kaggle datasets download seyitkaangunes/ntl-extra-api-passages
    kaggle datasets download prvsiyan/prvsiyans-extended-name-that-llm-dataset

Requirements
------------
* The ``kaggle`` executable must be on ``PATH`` (``pip install kaggle``).
* The CLI must be authenticated. It honours ``KAGGLE_USERNAME``/``KAGGLE_KEY``
  environment variables *or* ``~/.kaggle/kaggle.json``. The subprocess inherits
  the parent environment, so running under ``direnv`` (which loads ``.env``)
  is enough.

Subprocess failures and broken archives surface as :class:`KaggleError` so the
caller never has to guess whether the download actually succeeded.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

from config.get_absolute_path import get_absolute_path

# ---------------------------------------------------------------------------
# The ``kaggle`` CLI.
# ---------------------------------------------------------------------------
KAGGLE_COMMAND = "kaggle"


class KaggleError(RuntimeError):
    """Raised when the ``kaggle`` subprocess or the decompression step fails."""


# ---------------------------------------------------------------------------
# Source definitions: the exact Kaggle command AND where its archive must land.
# Keeping these as small dataclasses makes it trivial to register more datasets
# later (e.g. the open-pool / proxy-passage sources from ``to-do.txt``).
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KaggleSource:
    """One Kaggle download: the CLI args plus where the archive must live."""

    name: str
    kaggle_args: tuple[str, ...]
    target_dir: Path
    #: Files that must exist in ``target_dir`` after decompression. This is the
    #: contract that guarantees ``Datasets.py`` can pick the data back up.
    expected_files: tuple[str, ...] = ()


#: Official competition archives -> data/name-that-llm/ (OfficialTrainingDataset).
OFFICIAL_COMPETITION = "name-that-llm"
OFFICIAL_DIR_NAME = "name-that-llm"
OFFICIAL_KAGGLE_ARGS = ("competitions", "download", "-c", OFFICIAL_COMPETITION)
OFFICIAL_EXPECTED_FILES = ("train.csv", "test.csv")

#: External response-corpus archives -> data/name-that-llm-response-corpus/
#: (ResponseCorpusDataset reads the *_wide.parquet views).
RESPONSE_CORPUS_DATASET = "olegzholobov/name-that-llm-response-corpus"
RESPONSE_CORPUS_DIR_NAME = "name-that-llm-response-corpus"
RESPONSE_CORPUS_KAGGLE_ARGS = ("datasets", "download", RESPONSE_CORPUS_DATASET)
RESPONSE_CORPUS_EXPECTED_FILES = (
    "external_short_wide.parquet",
    "external_all_wide.parquet",
)

#: External open-pool archives -> data/name-that-llm-open-pool/
#: (OpenPoolDataset reads ntl_open_pool.parquet).
OPEN_POOL_DATASET = "crtproduction/name-that-llm-open-pool"
OPEN_POOL_DIR_NAME = "name-that-llm-open-pool"
OPEN_POOL_KAGGLE_ARGS = ("datasets", "download", OPEN_POOL_DATASET)
OPEN_POOL_EXPECTED_FILES = ("ntl_open_pool.parquet",)

#: Extra GPT proxy-passage archives -> data/ntl-gpt-proxy-passages/
#: (GptProxyPassagesDataset reads ntl_gpt_proxy_passages.csv).
GPT_PROXY_PASSAGES_DATASET = "kaplinskiy/ntl-gpt-proxy-passages"
GPT_PROXY_PASSAGES_DIR_NAME = "ntl-gpt-proxy-passages"
GPT_PROXY_PASSAGES_KAGGLE_ARGS = ("datasets", "download", GPT_PROXY_PASSAGES_DATASET)
GPT_PROXY_PASSAGES_EXPECTED_FILES = ("ntl_gpt_proxy_passages.csv",)

#: Extra API-passage archives -> data/ntl-extra-api-passages/
#: (NtlExtraApiPassagesDataset reads ntl_extra_passages_claude.csv).
NTL_EXTRA_API_PASSAGES_DATASET = "seyitkaangunes/ntl-extra-api-passages"
NTL_EXTRA_API_PASSAGES_DIR_NAME = "ntl-extra-api-passages"
NTL_EXTRA_API_PASSAGES_KAGGLE_ARGS = ("datasets", "download", NTL_EXTRA_API_PASSAGES_DATASET)
NTL_EXTRA_API_PASSAGES_EXPECTED_FILES = ("ntl_extra_passages_claude.csv",)

#: Extended Name-That-LLM archives -> data/name-that-llm-extended/
#: (ExtendedNameThatLlmDataset reads passages_clean.csv, the dataset's
#: funnel-passing clean subset, which already carries the official
#: id | prompt_id | text | model schema).
EXTENDED_NAME_THAT_LLM_DATASET = "prvsiyan/prvsiyans-extended-name-that-llm-dataset"
EXTENDED_NAME_THAT_LLM_DIR_NAME = "name-that-llm-extended"
EXTENDED_NAME_THAT_LLM_KAGGLE_ARGS = ("datasets", "download", EXTENDED_NAME_THAT_LLM_DATASET)
EXTENDED_NAME_THAT_LLM_EXPECTED_FILES = ("passages_clean.csv",)

#: Prvsiyan own-prompt generations archives -> data/ntl-own-prompt-generations-v1/
#: (NtlOwnPromptGenerationsDataset reads generated_v1.csv).
NTL_OWN_PROMPT_GENERATIONS_DATASET = "prvsiyan/ntl-own-prompt-generations-v1"
NTL_OWN_PROMPT_GENERATIONS_DIR_NAME = "ntl-own-prompt-generations-v1"
NTL_OWN_PROMPT_GENERATIONS_KAGGLE_ARGS = ("datasets", "download", NTL_OWN_PROMPT_GENERATIONS_DATASET)
NTL_OWN_PROMPT_GENERATIONS_EXPECTED_FILES = ("generated_v1.csv",)


def _data_dir() -> Path:
    """Repo-root ``data/`` directory (same resolution Datasets.py uses)."""
    return get_absolute_path("data")


def official_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The official competition download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="official",
        kaggle_args=OFFICIAL_KAGGLE_ARGS,
        target_dir=base / OFFICIAL_DIR_NAME,
        expected_files=OFFICIAL_EXPECTED_FILES,
    )


def response_corpus_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The external response-corpus download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="response_corpus",
        kaggle_args=RESPONSE_CORPUS_KAGGLE_ARGS,
        target_dir=base / RESPONSE_CORPUS_DIR_NAME,
        expected_files=RESPONSE_CORPUS_EXPECTED_FILES,
    )


def open_pool_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The external open-pool download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="open_pool",
        kaggle_args=OPEN_POOL_KAGGLE_ARGS,
        target_dir=base / OPEN_POOL_DIR_NAME,
        expected_files=OPEN_POOL_EXPECTED_FILES,
    )


def gpt_proxy_passages_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The extra GPT proxy-passages download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="gpt_proxy_passages",
        kaggle_args=GPT_PROXY_PASSAGES_KAGGLE_ARGS,
        target_dir=base / GPT_PROXY_PASSAGES_DIR_NAME,
        expected_files=GPT_PROXY_PASSAGES_EXPECTED_FILES,
    )


def ntl_extra_api_passages_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The extra API-passages download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="ntl_extra_api_passages",
        kaggle_args=NTL_EXTRA_API_PASSAGES_KAGGLE_ARGS,
        target_dir=base / NTL_EXTRA_API_PASSAGES_DIR_NAME,
        expected_files=NTL_EXTRA_API_PASSAGES_EXPECTED_FILES,
    )


def extended_name_that_llm_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The extended Name-That-LLM download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="extended_name_that_llm",
        kaggle_args=EXTENDED_NAME_THAT_LLM_KAGGLE_ARGS,
        target_dir=base / EXTENDED_NAME_THAT_LLM_DIR_NAME,
        expected_files=EXTENDED_NAME_THAT_LLM_EXPECTED_FILES,
    )


def ntl_own_prompt_generations_source(*, data_dir: Path | None = None) -> KaggleSource:
    """The prvsiyan own-prompt-generations (v1) download source."""
    base = data_dir if data_dir is not None else _data_dir()
    return KaggleSource(
        name="ntl_own_prompt_generations",
        kaggle_args=NTL_OWN_PROMPT_GENERATIONS_KAGGLE_ARGS,
        target_dir=base / NTL_OWN_PROMPT_GENERATIONS_DIR_NAME,
        expected_files=NTL_OWN_PROMPT_GENERATIONS_EXPECTED_FILES,
    )


def all_sources(*, data_dir: Path | None = None) -> tuple[KaggleSource, ...]:
    """All datasets bootstrapped by ``Datasets.py``, in stable order."""
    return (
        official_source(data_dir=data_dir),
        response_corpus_source(data_dir=data_dir),
        open_pool_source(data_dir=data_dir),
        gpt_proxy_passages_source(data_dir=data_dir),
        ntl_extra_api_passages_source(data_dir=data_dir),
        extended_name_that_llm_source(data_dir=data_dir),
        ntl_own_prompt_generations_source(data_dir=data_dir),
    )


# ---------------------------------------------------------------------------
# The subprocess layer: run the kaggle CLI.
# ---------------------------------------------------------------------------
def _run_kaggle(
    *args: str, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Spawn ``kaggle <args>`` as a subprocess.

    The stdout/stderr are captured so a clean one-line error can be raised on
    failure instead of scattering CLI noise across the notebook.
    """
    command = [KAGGLE_COMMAND, *args]
    try:
        return subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, check=False
        )
    except FileNotFoundError as exc:
        raise KaggleError(
            f"'{KAGGLE_COMMAND}' was not found on PATH. "
            "Install it with 'pip install kaggle' and ensure it is on PATH."
        ) from exc


def _newest_zip_in(target_dir: Path, before: set[Path]) -> Path | None:
    """Return the most recently created ``*.zip`` not present before the run."""
    candidates = [
        p for p in target_dir.glob("*.zip")
        if p not in before and p.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


# ---------------------------------------------------------------------------
# Decompression.
# ---------------------------------------------------------------------------
def _extract_archive(archive: Path, source: KaggleSource) -> None:
    """Decompress ``archive`` into ``source.target_dir``.

    Extraction happens in a throwaway staging dir first, then the contents are
    moved into place. If the archive wraps everything in a single top-level
    folder (some Kaggle exports do), that folder is flattened away so the files
    land directly in ``target_dir`` -- exactly where ``Datasets.py`` looks.
    """
    target_dir = source.target_dir
    staging = target_dir.parent / f".{target_dir.name}.staging"
    if staging.exists():
        shutil.rmtree(staging)

    try:
        staging.mkdir(parents=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(staging)

        entries = list(staging.iterdir())
        root = entries[0] if len(entries) == 1 and entries[0].is_dir() else staging

        target_dir.mkdir(parents=True, exist_ok=True)
        for item in root.iterdir():
            dest = target_dir / item.name
            if dest.exists() or dest.is_symlink():
                if dest.is_dir() and not dest.is_symlink():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            shutil.move(str(item), str(dest))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _verify(source: KaggleSource) -> None:
    """Fail loudly if the downloaded data does not satisfy Datasets.py's needs."""
    missing = [
        name for name in source.expected_files
        if not (source.target_dir / name).exists()
    ]
    if missing:
        listing = sorted(p.name for p in source.target_dir.iterdir())
        raise KaggleError(
            f"[{source.name}] download produced no expected files {missing}. "
            f"Directory {source.target_dir} contains: {listing}"
        )


# ---------------------------------------------------------------------------
# Public download API.
# ---------------------------------------------------------------------------
def download(
    source: KaggleSource, *, overwrite: bool = False, remove_archive: bool = True
) -> Path:
    """Download and decompress one ``KaggleSource`` into its target directory.

    Parameters
    ----------
    source : KaggleSource
        The dataset to fetch (see ``official_source`` / ``response_corpus_source``).
    overwrite : bool
        If ``False`` (default) and every ``expected_files`` already exists, the
        download is skipped. Pass ``True`` to re-fetch and replace.
    remove_archive : bool
        Whether to delete the intermediate ``.zip`` after extraction (default
        ``True`` keeps the target directory clean for ``Datasets.py``).

    Returns
    -------
    Path
        The target directory now holding the decompressed data.
    """
    target_dir = source.target_dir

    # Idempotency: if the data Datasets.py needs is already in place, do nothing.
    if not overwrite and target_dir.exists():
        have = [
            name for name in source.expected_files
            if (target_dir / name).exists()
        ]
        if len(have) == len(source.expected_files):
            print(
                f"[{source.name}] already present at {target_dir}; skipping "
                "(pass overwrite=True to re-download)."
            )
            return target_dir

    archive = _download_archive(source)
    try:
        _extract_archive(archive, source)
    finally:
        if remove_archive:
            archive.unlink(missing_ok=True)
    _verify(source)
    print(f"[{source.name}] -> {target_dir}")
    return target_dir


def _download_archive(source: KaggleSource) -> Path:
    """Run the kaggle subprocess for ``source`` and return the downloaded zip."""
    target_dir = source.target_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    before = {p for p in target_dir.glob("*.zip")}

    proc = _run_kaggle(*source.kaggle_args, cwd=target_dir)
    if proc.returncode != 0:
        raise KaggleError(
            f"[{source.name}] '{KAGGLE_COMMAND}' failed (rc={proc.returncode}).\n"
            f"stdout: {proc.stdout.strip()}\nstderr: {proc.stderr.strip()}"
        )

    archive = _newest_zip_in(target_dir, before)
    if archive is None:
        raise KaggleError(
            f"[{source.name}] '{KAGGLE_COMMAND}' exited 0 but produced no .zip "
            f"in {target_dir}."
        )
    return archive


def download_official(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the official Name-That-LLM competition data."""
    return download(official_source(data_dir=data_dir), **kwargs)


def download_response_corpus(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the external response-corpus dataset."""
    return download(response_corpus_source(data_dir=data_dir), **kwargs)


def download_open_pool(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the external open-pool dataset."""
    return download(open_pool_source(data_dir=data_dir), **kwargs)


def download_gpt_proxy_passages(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the extra GPT proxy-passages dataset."""
    return download(gpt_proxy_passages_source(data_dir=data_dir), **kwargs)


def download_ntl_extra_api_passages(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the extra API-passages dataset."""
    return download(ntl_extra_api_passages_source(data_dir=data_dir), **kwargs)


def download_extended_name_that_llm(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the extended Name-That-LLM dataset."""
    return download(extended_name_that_llm_source(data_dir=data_dir), **kwargs)


def download_ntl_own_prompt_generations(*, data_dir: Path | None = None, **kwargs) -> Path:
    """Download + decompress the prvsiyan own-prompt-generations (v1) dataset."""
    return download(ntl_own_prompt_generations_source(data_dir=data_dir), **kwargs)


def download_all(*, data_dir: Path | None = None, **kwargs) -> dict[str, Path]:
    """Download every dataset ``Datasets.py`` bootstraps.

    Returns
    -------
    dict[str, Path]
        Mapping of dataset name -> decompressed target directory, ready for
        ``OfficialTrainingDataset`` / ``ResponseCorpusDataset``.
    """
    results: dict[str, Path] = {}
    for source in all_sources(data_dir=data_dir):
        results[source.name] = download(source, **kwargs)
    return results


# ---------------------------------------------------------------------------
# CLI entrypoint: ``python -m name_that_llm``
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Command-line wrapper around the downloaders."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="name_that_llm",
        description="Download the Kaggle datasets used by Datasets.py.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--official",
        action="store_true",
        help="Download the official name-that-llm competition data.",
    )
    group.add_argument(
        "--response-corpus",
        action="store_true",
        help="Download the olegzholobov response-corpus dataset.",
    )
    group.add_argument(
        "--open-pool",
        action="store_true",
        help="Download the crtproduction name-that-llm-open-pool dataset.",
    )
    group.add_argument(
        "--gpt-proxy-passages",
        action="store_true",
        help="Download the kaplinskiy ntl-gpt-proxy-passages dataset.",
    )
    group.add_argument(
        "--ntl-extra-api-passages",
        action="store_true",
        help="Download the seyitkaangunes ntl-extra-api-passages dataset.",
    )
    group.add_argument(
        "--extended-name-that-llm",
        action="store_true",
        help="Download the prvsiyan extended-name-that-llm dataset.",
    )
    group.add_argument(
        "--ntl-own-prompt-generations",
        action="store_true",
        help="Download the prvsiyan ntl-own-prompt-generations-v1 dataset.",
    )
    group.add_argument(
        "--all",
        action="store_true",
        default=True,
        help="Download every dataset Datasets.py bootstraps (default).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download even if the expected files already exist.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep the downloaded .zip after decompression.",
    )
    args = parser.parse_args(argv)

    kwargs = {"overwrite": args.overwrite, "remove_archive": not args.keep_archive}

    if args.official:
        download_official(**kwargs)
    elif args.response_corpus:
        download_response_corpus(**kwargs)
    elif args.open_pool:
        download_open_pool(**kwargs)
    elif args.gpt_proxy_passages:
        download_gpt_proxy_passages(**kwargs)
    elif args.ntl_extra_api_passages:
        download_ntl_extra_api_passages(**kwargs)
    elif args.extended_name_that_llm:
        download_extended_name_that_llm(**kwargs)
    elif args.ntl_own_prompt_generations:
        download_ntl_own_prompt_generations(**kwargs)
    else:
        download_all(**kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "KaggleError",
    "KaggleSource",
    "official_source",
    "response_corpus_source",
    "open_pool_source",
    "gpt_proxy_passages_source",
    "ntl_extra_api_passages_source",
    "extended_name_that_llm_source",
    "ntl_own_prompt_generations_source",
    "all_sources",
    "download",
    "download_official",
    "download_response_corpus",
    "download_open_pool",
    "download_gpt_proxy_passages",
    "download_ntl_extra_api_passages",
    "download_extended_name_that_llm",
    "download_ntl_own_prompt_generations",
    "download_all",
    "main",
]
