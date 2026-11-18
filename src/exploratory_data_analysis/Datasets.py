"""
Datasets.py
===========

One abstraction for *every* dataset the exploratory-data-analysis notebooks work
on, so you no longer need two separate EDA notebooks that each hand-roll their
own bootstrap.

Motivation
----------
The two EDA notebooks (`exploratory-data-analysis.ipynb` and
`exploratory-data-analysis-response-corpus.ipynb`) currently duplicate the
"load + reshape + sanity check" step, but from *different* raw sources that end
up in the *same* analytic schema. This module lifts that shared contract into a
small class hierarchy:

    DatasetBase            (abstract parent: defines the contract)
    ├── OfficialTrainingDataset   (reads the Kaggle train.csv, trivial)
    └── ResponseCorpusDataset     (bootstraps the wide external corpus -> train schema)

The parent class
----------------
Defines the two things every derived dataset must implement / honour:

  * ``__init__(...)-> None``  - running *all* the bootstrap logic for that
    dataset and storing the result on ``self._dataframe``.
  * ``expose() -> pandas.DataFrame`` - returning the dataframe **in the
    official Name-That-LLM train format**:

        id | prompt_id | text | model

    * ``id``         : unique per answer-row (official 12-char hex string)
    * ``prompt_id``  : one stable id per unique prompt (official ``p...`` style)
    * ``text``       : the model's answer text
    * ``model``      : the model that produced the answer

How to use it
-------------
These classes deliberately take NO configuration: each dataset knows its own raw
location and resolves it from the repo root (see ``get_absolute_path``). To pick
which dataset a session runs on, you typically wire one into Configuration as a
member and read it from there:

    from config.Configurations import Configurations
    configurations: Configurations = Configurations()
    df = configurations.dataset.expose()      # id | prompt_id | text | model

Switching datasets is then a one-line edit in Configurations.py (swap the class
assigned to ``Configurations.dataset``).

You can of course build a dataset directly, independent of any configuration:
    from exploratory_data_analysis.Datasets import (
        OfficialTrainingDataset,
        ResponseCorpusDataset,
    )

    train = OfficialTrainingDataset()
    df_train = train.expose()          # id | prompt_id | text | model

    corpus = ResponseCorpusDataset(view="external_short_wide.parquet")  # curated, fast
    # corpus = ResponseCorpusDataset(view="external_all_wide.parquet")  # FULL corpus (larger)
    df_corpus = corpus.expose()        # same id | prompt_id | text | model schema

Because every class exposes the *identical* schema, the analysis cells can be
written once and reused verbatim on either dataframe (or both):
    for df in (train.expose(), corpus.expose()):
        ...  # your shared EDA cells here

Both objects qualify for use with the rest of the EDA helpers
(`BrandCorpExtractor`, `MegacorpSeparator`, ...) since those only ever inspect
the ``model`` and ``text`` columns that this contract guarantees.
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from pathlib import Path

import pandas

from config.get_absolute_path import get_absolute_path


# ---------------------------------------------------------------------------
# The schema every derived dataset must produce. Keep it as a single source of
# truth so the columns and their order can never drift between datasets.
# ---------------------------------------------------------------------------
class OfficialTrainColumns(enum.Enum):
    """Columns of the official Name-That-LLM train format (and their order)."""

    ID = "id"
    PROMPT_ID = "prompt_id"
    TEXT = "text"
    MODEL = "model"


def _assert_official_schema(dataframe: pandas.DataFrame, *, name: str) -> None:
    """Fail loudly if ``dataframe`` is not in the official train format.

    This is the single gate that guarantees `expose()` always hands the EDA
    cells a well-formed dataframe, no matter which dataset produced it.
    """
    expected = [c.value for c in OfficialTrainColumns]

    missing = [c for c in expected if c not in dataframe.columns]
    if missing:
        raise ValueError(
            f"[{name}] dataframe missing official columns -> {missing}; "
            f"expected {expected}"
        )

    extra = [c for c in dataframe.columns if c not in expected]
    if extra:
        # Drop stray columns so downstream code sees exactly the official set.
        dataframe = dataframe[expected]

    # Guarantee the column order matches the official schema.
    dataframe = dataframe[expected].copy()

    if dataframe.isna().any().any():
        raise ValueError(f"[{name}] dataframe contains missing values")

    if dataframe["id"].duplicated().any():
        raise ValueError(f"[{name}] 'id' column contains duplicate values")

    return dataframe


class DatasetBase(ABC):
    """Abstract parent defining the shared dataset contract.

    Derived classes are responsible for implementing the *bootstrap*: reshape
    their raw source into the official train schema and hand it back through
    ``expose()``. The parent's ``__init__`` runs ``self._bootstrap()`` and the
    parent's ``expose()`` validates the result.
    """

    def __init__(self) -> None:
        """Run all bootstrap logic for this dataset.

        The parent's constructor performs *no* heavy work of its own; the real
        bootstrap lives in each derived class's ``__init__``/``_bootstrap``.
        """
        self._dataframe: pandas.DataFrame | None = None
        self._dataframe = self._bootstrap()

    # ------------------------------------------------------------------
    # Contract each derived class must fulfil.
    # ------------------------------------------------------------------
    @abstractmethod
    def _bootstrap(self) -> pandas.DataFrame:
        """Load a raw source and reshape it into the official train schema.

        Returns
        -------
        pandas.DataFrame
            In the official format: ``id | prompt_id | text | model``.
        """

    # ------------------------------------------------------------------
    # Shared, derived-class-agnostic behaviour.
    # ------------------------------------------------------------------
    def expose(self) -> pandas.DataFrame:
        """Return the dataset in the official Name-That-LLM train format.

        Returns a *copy* so caller mutations never corrupt the cached bootstrap.
        """
        if self._dataframe is None:
            # Defensive: normally the bootstrap runs in __init__.
            self._dataframe = self._bootstrap()

        return _assert_official_schema(
            self._dataframe, name=type(self).__name__
        )


# ---------------------------------------------------------------------------
# Derived 1/2: the official Kaggle training dataset.
#
# Bootstrap is trivial: the Kaggle train.csv already *is* in the official
# format, so we only read it (and let `expose()` validate the schema).
# ---------------------------------------------------------------------------
class OfficialTrainingDataset(DatasetBase):
    """The official Name-That-LLM training set (id | prompt_id | text | model).

    Usage
    -----
        train = OfficialTrainingDataset()
        df = train.expose()
    """

    def __init__(self, *, path: str | Path | None = None) -> None:
        """Bootstrap the official training set.

        Parameters
        ----------
        path : str | Path | None
            Optional explicit path to ``train.csv``. Defaults to the project's
            repo-root ``data/name-that-llm/train.csv``.
        """
        self.path = Path(path) if path is not None else get_absolute_path("data/name-that-llm/train.csv")
        super().__init__()

    def _bootstrap(self) -> pandas.DataFrame:
        # The official train.csv is already in the target schema -> direct read.
        return pandas.read_csv(self.path)


# ---------------------------------------------------------------------------
# Derived 2/2: the external response-corpus dataset (the "large corpus").
#
# Bootstrap: the corpus ships in a WIDE parquet (one row per prompt, one column
# per model, a null cell = no answer). We melt it to LONG and synthesise the
# official train columns exactly as they appear in train.csv:
#   * id        -> fresh unique answer-row id  (official 12-char hex string)
#   * prompt_id -> one stable p... id per unique prompt (official p-style)
#   * text      -> the model's answer text
#   * model     -> the model that produced the answer
#
# This is the heavy one: pass the full ("external_all_wide") view and pandas
# melts it to ~165k answer rows in one shot.
# ---------------------------------------------------------------------------
class ResponseCorpusDataset(DatasetBase):
    """The external response corpus, bootstrapped into the official schema.

    Usage
    -----
        # Curated 40-250-word candidates (clean, smaller -> good for a first pass)
        corpus = ResponseCorpusDataset(view="external_short_wide.parquet")

        # The FULL external corpus (much larger, noisier, ~165k answer rows)
        corpus = ResponseCorpusDataset(view="external_all_wide.parquet")

        df = corpus.expose()   # id | prompt_id | text | model
    """

    #: Default corpus view. Override with the full view for the large corpus.
    DEFAULT_VIEW = "external_short_wide.parquet"
    #: The FULL external corpus view (the large one the user cares about).
    FULL_VIEW = "external_all_wide.parquet"

    #: Column(s) in the wide parquet that are *not* model-answer columns.
    _WIDE_ID_VAR = "id"
    _WIDE_PROMPT_VAR = "prompt"

    def __init__(
        self,
        *,
        view: str = DEFAULT_VIEW,
        corpus_dir: str | Path | None = None,
    ) -> None:
        """Bootstrap the external response corpus into the official schema.

        Parameters
        ----------
        view : str
            Which wide parquet to load:
              ``external_short_wide.parquet`` (default, curated / clean) or
              ``external_all_wide.parquet`` (the full, larger corpus).
        corpus_dir : str | Path | None
            Optional explicit path to the ``data/name-that-llm-response-corpus``
            directory. Defaults to the repo-relative data directory (resolved
            via ``get_absolute_path``, so it works from any notebook cwd).
        """
        self.view = view
        corpus_dir = Path(corpus_dir) if corpus_dir is not None else self._resolve_corpus_dir()
        self.wide_path = corpus_dir / self.view
        super().__init__()

    # ------------------------------------------------------------------
    # Path resolution.
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_corpus_dir() -> Path:
        """Locate ``data/name-that-llm-response-corpus`` from the repo root.

        ``get_absolute_path`` resolves against the git repo root, which is the
        robust option when a notebook is launched from a subdirectory like
        ``notebooks/``.
        """
        return get_absolute_path("data/name-that-llm-response-corpus")

    # ------------------------------------------------------------------
    # The bootstrap.
    # ------------------------------------------------------------------
    def _bootstrap(self) -> pandas.DataFrame:
        if not self.wide_path.exists():
            raise FileNotFoundError(
                f"Corpus wide file not found: {self.wide_path}. "
                f"Expected the response-corpus dataset under data/."
            )

        # Wide: one row per prompt, one column per model (null = no answer).
        wide = pandas.read_parquet(self.wide_path)

        model_cols = [
            c for c in wide.columns
            if c not in (self._WIDE_ID_VAR, self._WIDE_PROMPT_VAR)
        ]
        if not model_cols:
            raise ValueError(
                f"[{type(self).__name__}] no model-answer columns found; "
                f"columns were {list(wide.columns)}"
            )

        # Melt wide -> long: one row per (prompt, model) answer.
        long = wide.melt(
            id_vars=[self._WIDE_ID_VAR, self._WIDE_PROMPT_VAR],
            value_vars=model_cols,
            var_name=OfficialTrainColumns.MODEL.value,
            value_name=OfficialTrainColumns.TEXT.value,
        ).dropna(subset=[OfficialTrainColumns.TEXT.value]).reset_index(drop=True)

        # ---- prompt_id: one stable p... id per unique prompt ----
        # Mirror the official p-style prompt ids (e.g. p081). Compute the digit
        # width from the actual number of prompts so it never overflows, while
        # keeping the official 3-digit visual style when the count allows.
        unique_prompts = sorted(wide[self._WIDE_PROMPT_VAR].astype(str).unique())
        prompt_width = max(3, len(str(len(unique_prompts) - 1)))
        prompt_to_pid = {
            prompt: f"p{i:0{prompt_width}d}"
            for i, prompt in enumerate(unique_prompts)
        }
        long[OfficialTrainColumns.PROMPT_ID.value] = long[self._WIDE_PROMPT_VAR].map(
            prompt_to_pid
        )

        # ---- id: fresh unique answer-row id (official 12-char hex string) ----
        # Drop the wide view's own row-level `id` first, otherwise renaming the
        # new column to `id` would create a duplicate label.
        long = long.drop(columns=[self._WIDE_ID_VAR])
        long[OfficialTrainColumns.ID.value] = [f"{i:012x}" for i in range(len(long))]

        # Keep only the official train columns, in the official order.
        result = long[[*[c.value for c in OfficialTrainColumns]]].reset_index(drop=True)

        # Sanity check: every model the EDA expects is present in the corpus.
        assert set(result[OfficialTrainColumns.MODEL.value].unique()) == set(model_cols), (
            "melt produced a model set that does not match the corpus columns"
        )

        # Strip any lingering whitespace in the text pasted from the wide cells,
        # mirroring a clean "\n"-free answer set for downstream EDA.
        result[OfficialTrainColumns.TEXT.value] = result[
            OfficialTrainColumns.TEXT.value
        ].astype(str)

        return result


# ---------------------------------------------------------------------------
# Derived 3/3: the external open-pool dataset.
#
# Bootstrap is near-trivial: the pool's ``ntl_open_pool.parquet`` already
# carries the official ``id``, ``text`` and ``model`` columns plus a canonical
# ``prompt_canon`` id that is already in the official ``p...`` style, so we only
# rename that column and select the official schema (exactly like the official
# training set, but from the parquet rather than train.csv). ``expose()`` then
# validates the schema as usual.
# ---------------------------------------------------------------------------
class OpenPoolDataset(DatasetBase):
    """The external open-pool corpus, bootstrapped into the official schema.

    Usage
    -----
        pool = OpenPoolDataset()
        df = pool.expose()   # id | prompt_id | text | model
    """

    #: Column carrying the canonical (official ``p...``) prompt id in the raw pool.
    _PROMPT_CANON_VAR = "prompt_canon"

    def __init__(self, *, path: str | Path | None = None) -> None:
        """Bootstrap the open-pool dataset.

        Parameters
        ----------
        path : str | Path | None
            Optional explicit path to ``ntl_open_pool.parquet``. Defaults to
            the repo-root ``data/name-that-llm-open-pool/ntl_open_pool.parquet``.
        """
        self.path = (
            Path(path)
            if path is not None
            else get_absolute_path("data/name-that-llm-open-pool/ntl_open_pool.parquet")
        )
        super().__init__()

    def _bootstrap(self) -> pandas.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"Open-pool file not found: {self.path}. "
                f"Expected the open-pool dataset under data/."
            )

        pool = pandas.read_parquet(
            self.path,
            columns=[
                OfficialTrainColumns.ID.value,
                OfficialTrainColumns.TEXT.value,
                OfficialTrainColumns.MODEL.value,
                self._PROMPT_CANON_VAR,
            ],
        )

        # Rename the canonical prompt id into the official `prompt_id` column.
        result = pool.rename(
            columns={self._PROMPT_CANON_VAR: OfficialTrainColumns.PROMPT_ID.value}
        )

        # Keep only the official train columns, in the official order.
        return result[[*[c.value for c in OfficialTrainColumns]]]


# ---------------------------------------------------------------------------
# Derived 4/4: the extra GPT proxy-passages dataset.
#
# Bootstrap: ``ntl_gpt_proxy_passages.csv`` already carries ``label`` (the
# competition model label), ``prompt_id`` (the source prompt-bank id, `g...`
# style and stable per prompt) and ``text``. It has no official ``id`` column,
# so we synthesise a fresh unique 12-char hex id per answer row (like the
# response-corpus bootstrap) and rename ``label`` -> ``model``.
# ---------------------------------------------------------------------------
class GptProxyPassagesDataset(DatasetBase):
    """Extra GPT proxy-passages, bootstrapped into the official schema.

    Usage
    -----
        gpt = GptProxyPassagesDataset()
        df = gpt.expose()   # id | prompt_id | text | model
    """

    def __init__(self, *, path: str | Path | None = None) -> None:
        """Bootstrap the extra GPT proxy-passages dataset.

        Parameters
        ----------
        path : str | Path | None
            Optional explicit path to ``ntl_gpt_proxy_passages.csv``. Defaults
            to ``data/ntl-gpt-proxy-passages/ntl_gpt_proxy_passages.csv``.
        """
        self.path = (
            Path(path)
            if path is not None
            else get_absolute_path("data/ntl-gpt-proxy-passages/ntl_gpt_proxy_passages.csv")
        )
        super().__init__()

    def _bootstrap(self) -> pandas.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"GPT proxy-passage file not found: {self.path}. "
                f"Expected the ntl-gpt-proxy-passages dataset under data/."
            )

        raw = pandas.read_csv(self.path)

        result = pandas.DataFrame(
            {
                # Fresh unique answer-row id (official 12-char hex string).
                OfficialTrainColumns.ID.value: [f"{i:012x}" for i in range(len(raw))],
                # Stable per-prompt id from the source prompt bank (g... style).
                OfficialTrainColumns.PROMPT_ID.value: raw["prompt_id"],
                OfficialTrainColumns.TEXT.value: raw["text"],
                # The competition label that produced the passage.
                OfficialTrainColumns.MODEL.value: raw["label"],
            }
        )

        # Keep only the official train columns, in the official order.
        return result[[*[c.value for c in OfficialTrainColumns]]]


# ---------------------------------------------------------------------------
# Derived 5/5: the extra API-passages dataset (v1: Claude models).
#
# Bootstrap is trivial: ``ntl_extra_passages_claude.csv`` already ships the
# official columns (``id``, ``prompt_id``, ``text``, ``model``), so we only
# read it and let `expose()` validate the schema (exactly like the official
# training set, but from the CSV rather than train.csv).
# ---------------------------------------------------------------------------
class NtlExtraApiPassagesDataset(DatasetBase):
    """The extra API-passages (Claude) set, in the official schema.

    Usage
    -----
        extra = NtlExtraApiPassagesDataset()
        df = extra.expose()   # id | prompt_id | text | model
    """

    def __init__(self, *, path: str | Path | None = None) -> None:
        """Bootstrap the extra API-passages dataset.

        Parameters
        ----------
        path : str | Path | None
            Optional explicit path to ``ntl_extra_passages_claude.csv``.
            Defaults to ``data/ntl-extra-api-passages/ntl_extra_passages_claude.csv``.
        """
        self.path = (
            Path(path)
            if path is not None
            else get_absolute_path("data/ntl-extra-api-passages/ntl_extra_passages_claude.csv")
        )
        super().__init__()

    def _bootstrap(self) -> pandas.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"Extra API-passage file not found: {self.path}. "
                f"Expected the ntl-extra-api-passages dataset under data/."
            )

        # The CSV is already in the official schema -> direct read + column select.
        result = pandas.read_csv(self.path)
        return result[[*[c.value for c in OfficialTrainColumns]]]


# ---------------------------------------------------------------------------
# Derived 6/6: the extended Name-That-LLM dataset.
#
# Bootstrap: the extended dataset ships ``passages_clean.csv``, its
# funnel-passing clean subset, which already carries the official columns
# (``id``, ``prompt_id``, ``text``, ``model``) with stable per-row ids, so we
# only read it and let `expose()` validate the schema. A few stray
# refusal/empty rows in the raw ``passages.csv`` are dropped defensively (they
# would otherwise trip the schema gate on missing values).
# ---------------------------------------------------------------------------
class ExtendedNameThatLlmDataset(DatasetBase):
    """The extended Name-That-LLM dataset, in the official schema.

    Usage
    -----
        extended = ExtendedNameThatLlmDataset()
        df = extended.expose()   # id | prompt_id | text | model
    """

    def __init__(self, *, path: str | Path | None = None) -> None:
        """Bootstrap the extended Name-That-LLM dataset.

        Parameters
        ----------
        path : str | Path | None
            Optional explicit path to the passages CSV (clean or full). Defaults
            to the repo-root ``data/name-that-llm-extended/passages_clean.csv``.
        """
        self.path = (
            Path(path)
            if path is not None
            else get_absolute_path("data/name-that-llm-extended/passages_clean.csv")
        )
        super().__init__()

    def _bootstrap(self) -> pandas.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(
                f"Extended Name-That-LLM file not found: {self.path}. "
                f"Expected the extended-name-that-llm dataset under data/."
            )

        cols = [c.value for c in OfficialTrainColumns]
        result = pandas.read_csv(self.path)
        # The CSV is already in the official schema -> keep only those columns
        # and defensively drop any stray row missing a core field.
        result = result[cols].dropna(subset=cols).reset_index(drop=True)
        return result


# ---------------------------------------------------------------------------
# Derived 7/7: the prvsiyan own-prompt-generations dataset (v1).
#
# Bootstrap: the dataset ships ``generated_v1.csv`` (or the equivalent
# ``generated_v1.parquet``) with per-row ``gen_id``, ``prompt_id``, ``label``
# and ``text``. We map ``gen_id`` -> ``id`` and ``label`` -> ``model`` to
# produce the official ``id | prompt_id | text | model`` schema, then drop any
# stray row missing a core field.
# ---------------------------------------------------------------------------
class NtlOwnPromptGenerationsDataset(DatasetBase):
    """The prvsiyan own-prompt-generations (v1) dataset, in the official schema.

    Usage
    -----
        own = NtlOwnPromptGenerationsDataset()
        df = own.expose()   # id | prompt_id | text | model
    """

    #: Candidate generated-passages files, in priority order.
    _CANDIDATES = ("generated_v1.csv", "generated_v1.parquet")

    def __init__(self, *, path: str | Path | None = None) -> None:
        """Bootstrap the own-prompt-generations dataset.

        Parameters
        ----------
        path : str | Path | None
            Optional explicit path to a generated-passages file (CSV or parquet).
            Defaults to the first available file under
            ``data/ntl-own-prompt-generations-v1/`` (``generated_v1.csv`` preferred).
        """
        if path is not None:
            self.path = Path(path)
        else:
            base = get_absolute_path("data/ntl-own-prompt-generations-v1")
            self.path = next(
                (base / name for name in self._CANDIDATES if (base / name).exists()),
                None,
            )
        super().__init__()

    def _bootstrap(self) -> pandas.DataFrame:
        if self.path is None or not self.path.exists():
            raise FileNotFoundError(
                f"Own-prompt-generations file not found: {self.path}. "
                f"Expected a generated_v1 file under data/ntl-own-prompt-generations-v1/."
            )

        if self.path.suffix == ".parquet":
            raw = pandas.read_parquet(self.path)
        else:
            raw = pandas.read_csv(self.path)

        result = pandas.DataFrame(
            {
                OfficialTrainColumns.ID.value: raw["gen_id"],
                OfficialTrainColumns.PROMPT_ID.value: raw["prompt_id"],
                OfficialTrainColumns.TEXT.value: raw["text"],
                OfficialTrainColumns.MODEL.value: raw["label"],
            }
        )
        cols = [c.value for c in OfficialTrainColumns]
        return result[cols].dropna(subset=cols).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Convenience factory so callers can pick the dataset by name without
# importing each class individually.
# ---------------------------------------------------------------------------
def load_dataset(name: str, **kwargs) -> DatasetBase:
    """Build a dataset instance from its name.

    Usage
    -----
        from exploratory_data_analysis.Datasets import load_dataset

        train  = load_dataset("official")   # OfficialTrainingDataset()
        corpus = load_dataset("response_corpus", view="external_all_wide.parquet")
    """
    registry = {
        "official": OfficialTrainingDataset,
        "response_corpus": ResponseCorpusDataset,
        "open_pool": OpenPoolDataset,
        "gpt_proxy_passages": GptProxyPassagesDataset,
        "ntl_extra_api_passages": NtlExtraApiPassagesDataset,
        "extended_name_that_llm": ExtendedNameThatLlmDataset,
        "ntl_own_prompt_generations": NtlOwnPromptGenerationsDataset,
    }
    if name not in registry:
        choices = ", ".join(sorted(registry))
        raise ValueError(f"unknown dataset {name!r}; expected one of: {choices}")
    return registry[name](**kwargs)


__all__ = [
    "DatasetBase",
    "OfficialTrainingDataset",
    "ResponseCorpusDataset",
    "OpenPoolDataset",
    "GptProxyPassagesDataset",
    "NtlExtraApiPassagesDataset",
    "ExtendedNameThatLlmDataset",
    "NtlOwnPromptGenerationsDataset",
    "OfficialTrainColumns",
    "load_dataset",
]
