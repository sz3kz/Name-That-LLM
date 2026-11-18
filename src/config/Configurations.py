"""
Configurations.py
=================

Central place to pick which dataset the analysis runs on and to hold the small,
dataset-agnostic tuning knobs.

Instead of storing raw file *paths*, Configuration now stores the **dataset
object itself** (see `exploratory_data_analysis.Datasets`). Every dataset
already knows its own raw location, so Configuration only has to decide *which*
dataset is active. To switch the active dataset you edit exactly one line here
-- swap the class assigned to ``Configurations.dataset`` (all datasets expose
the same official ``id | prompt_id | text | model`` schema).
"""

from exploratory_data_analysis.Datasets import (
    DatasetBase,
    ExtendedNameThatLlmDataset,
    NtlOwnPromptGenerationsDataset,
)


class TrainingConfigurations:
    portion_of_data_for_training: float = 0.8


class Configurations:
    # ------------------------------------------------------------------
    # The active dataset, provided as a fully bootstrapped object.
    #
    # To switch datasets, change which class (and constructor args) is
    # assigned to `dataset`:
    #
    #   dataset = OfficialTrainingDataset()                          # Kaggle train.csv
    #   dataset = ResponseCorpusDataset()                            # curated corpus
    #   dataset = ResponseCorpusDataset(view=ResponseCorpusDataset.FULL_VIEW)
    #   dataset = OpenPoolDataset()                                  # external open pool
    #   dataset = GptProxyPassagesDataset()                          # extra GPT proxy passages
    #   dataset = NtlExtraApiPassagesDataset()                       # extra API passages (Claude)
    #   dataset = ExtendedNameThatLlmDataset()                       # extended Name-That-LLM
    #   dataset = NtlOwnPromptGenerationsDataset()                   # prvsiyan own-prompt gens (v1)
    #
    # Consume it in notebooks/code via configurations.dataset.expose().
    # ------------------------------------------------------------------
    dataset: DatasetBase = NtlOwnPromptGenerationsDataset()

    # ------------------------------------------------------------------
    # Dataset-agnostic tuning knobs (none of these are dataset paths).
    # ------------------------------------------------------------------
    dataset_overview_row_count: int = 3
    random_state_seed: int = 4
    training_config: TrainingConfigurations = TrainingConfigurations()
