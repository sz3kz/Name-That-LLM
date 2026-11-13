class BrandCorpExtractor:
    def __init__(self, brand2megacorp):
        self.brand2megacorp = brand2megacorp

    def extract(self, model_name):
        for brand in self.brand2megacorp.keys():
            if model_name.startswith(brand):
                return self.brand2megacorp[brand]
        return None
