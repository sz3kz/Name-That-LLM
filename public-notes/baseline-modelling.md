
ML Analysis(3 iterations)
* Split (StratifiedGroupKFold, grouped by prompt_id)
* Dummy reference
* TF-IDF tokenization (during CV so n data is leaked)
* Baselines: TF-IDF only, features only, combined, each scored with balanced accuracy
* ensure no data-leackage -> same prompt_id answers inside one fold
* Error analysis
