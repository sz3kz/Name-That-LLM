class TrainingConfigurations:
    portion_of_data_for_training: float = 0.8


class Configurations:
    # train_dataset_path: pathlib.Path = get_absolute_path("datasets/train.csv")
    # test_dataset_path: pathlib.Path = get_absolute_path("datasets/test.csv")
    dataset_relative_directory_path: str = "../datasets/"
    train_dataset_path: str = f"{dataset_relative_directory_path}train.csv"
    test_dataset_path: str = f"{dataset_relative_directory_path}test.csv"
    dataset_overview_row_count: int = 3
    random_state_seed: int = 4
    training_config: TrainingConfigurations = TrainingConfigurations()
