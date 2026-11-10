import pandas


def apply_label(
    df: pandas.DataFrame, token: str, new_label: str | None = None
) -> pandas.DataFrame:
    """
    Find every model whose name contains `token` and relabel it.
    If new_label is None, the label becomes the token itself (e.g. token="gpt" -> label="gpt").
    Returns a new DataFrame (original is not modified).
    """
    if new_label is None:
        new_label = token

    df = df.copy()
    mask = df["model"].str.contains(token, case=False, regex=False)
    df.loc[mask, "org"] = new_label
    return df
