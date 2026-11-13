import pandas


class MegacorpSeparator:
    """Split a dataframe into one DataFrame per megacorp.

    The model -> megacorp mapping is supplied once at init; :meth:`separate`
    then slices any dataframe on demand. Each returned per-megacorp DataFrame
    does not carry the redundant ``org`` column -- the org is already implied
    by the dict key used to reference that DataFrame. The exact ``model``
    labels are always kept, since an intra-megacorp dataset must always be able
    to tell its individual models apart.
    """

    def __init__(self, model_to_org: dict):
        self.model_to_org = model_to_org

    def separate(
        self,
        df: pandas.DataFrame,
    ) -> dict[str, pandas.DataFrame]:
        """
        Return {megacorp: DataFrame-with-only-models-of-that-megacorp}.

        The ``org`` column is dropped from every per-megacorp DataFrame because
        it is redundant -- each DataFrame is referenced by its megacorp key.
        The exact ``model`` labels are always kept so intra-megacorp
        comparisons can still tell individual models apart.
        """
        labeled = df.assign(org=df["model"].map(self.model_to_org))
        result: dict[str, pandas.DataFrame] = {}
        for org, group in labeled.groupby("org"):
            group = group.drop(columns=["org"])  # redundant: == the dict key
            result[org] = group
        return result
