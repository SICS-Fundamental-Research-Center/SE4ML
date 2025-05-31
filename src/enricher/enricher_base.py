#!/usr/bin/env python3

import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularPredictor
from pathlib import Path
import shutil

class EnricherBase:
    
    def __init__(self, config_path: str) -> None:

        self.config_path = config_path
        with open(self.config_path, "r") as config_file:
            self.config = yaml.safe_load(config_file)        
        
        self.dataset = self.config.get("DATASET")
        self.target = self.config.get("DATASET_POOL") \
                                 .get(self.config.get("DATASET")) \
                                 .get("Target")
        self.selection_budget = self.config.get("SELECTION_BUDGET")
        # TODO: Remove suggestion budget since only SE4ML uses it.
        self.suggestion_budget = self.config.get("SUGGESTION_BUDGET")

        self.test_ratio = self.config.get("TEST_RATIO")
        self.valid_ratio = self.config.get("VALID_RATIO")
        assert 0 <= self.test_ratio <= 1, f"Invalid test ratio: {self.test_ratio}"
        assert 0 <= self.valid_ratio <= 1, f"Invalid valid ratio: {self.valid_ratio}"
        self.random_seed = self.config.get("RANDOM_SEED")
        self.eval_metric = self.config.get("EVAL_METRIC")
        self.ml_model = self.config.get("ML_MODEL")

        self.auto_clean = self.config.get("AUTOCLEAN")

        self.PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
        self.data_home = os.path.join(self.PROJECT_ROOT, "data", self.dataset)
        self.data_path = os.path.join(self.data_home, "main.csv")

        self.data, self.data_hot, self.data_test = None, None, None
        self.data_hot_aug, self.data_test_aug = None, None
        self.pre_leaderboard, self.post_leaderboard = None, None

    def enrich(self) -> None:
        raise NotImplementedError("The method enrich() is not implemented.")

    def data_init(self) -> None:
        self.data = pd.read_csv(self.data_path)
        self.data_hot, self.data_test = train_test_split(
            self.data, test_size=self.test_ratio, random_state=self.random_seed
        )

    def eval(self, data_hot: pd.DataFrame, data_test: pd.DataFrame) -> pd.DataFrame:
        assert data_hot is not None, "training data is None."
        assert data_test is not None, "test data is None."
        assert self.target in data_hot.columns, f"Target {self.target} not in data_hot columns."

        predictor = TabularPredictor(label=self.target, eval_metric=self.eval_metric).fit(data_hot)

        return predictor.leaderboard(data_test)

    def pre_eval(self) -> (str, float):
        self.pre_leaderboard = self.eval(self.data_hot, self.data_test)

        timestamp = pd.Timestamp.now().strftime("%m%d_%H%M")
        self.pre_leaderboard.to_csv(
            os.path.join(self.PROJECT_ROOT, "src/enricher/eval", 
                 f"pre_{self.dataset}_leaderboard_{timestamp}.csv"), index=False)

        if self.auto_clean:
            shutil.rmtree(os.path.join(self.PROJECT_ROOT, "src/AutogluonModels"))
            print("!!! [AUTOCLEAN] Removed DIR: AutogluonModels.")

        return self.pre_leaderboard.iloc[0]["model"], self.pre_leaderboard.iloc[0]["score_test"]

    def post_eval(self) -> (str, float):
        self.post_leaderboard = self.eval(self.data_hot_aug, self.data_test_aug)

        timestamp = pd.Timestamp.now().strftime("%m%d_%H%M")
        self.post_leaderboard.to_csv(
            os.path.join(self.PROJECT_ROOT, "src/enricher/eval", 
                 f"post_openfe_{self.dataset}_leaderboard_{timestamp}.csv"), index=False)

        if self.auto_clean:
            shutil.rmtree(os.path.join(self.PROJECT_ROOT, "src/AutogluonModels"))
            print("!!! [AUTOCLEAN] Removed DIR: AutogluonModels.")
            os.remove(os.path.join(self.PROJECT_ROOT, "src/openfe_tmp_data.feather"))
            print("!!! [AUTOCLEAN] Removed FILE: openfe_tmp_data.feature.")

        return self.post_leaderboard.iloc[0]["model"], self.post_leaderboard.iloc[0]["score_test"]
