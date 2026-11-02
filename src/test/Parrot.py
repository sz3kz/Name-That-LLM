class Parrot:
    def __init__(self, string: str):
        self.string: str = string

    def screetch(self):
        print(f"{self.string}")
