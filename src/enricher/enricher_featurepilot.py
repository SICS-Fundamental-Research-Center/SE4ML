#!/usr/bin/env python3

import subprocess
import os
import pandas as pd
from sklearn.model_selection import train_test_split
import re

from .enricher_base import EnricherBase


class EnricherFeaturePilot(EnricherBase):

    def __init__(self, config: str) -> None:
        super().__init__(config=config)

    def _clean_column_name(self, name):
        name = name.strip()
        name = str(name).replace(" ", "_").replace("(", "_").replace(")", "_").replace("*", "star")
        name = re.sub(r"[ /\\\"\'%:(),-]", "_", name)
        name = re.sub(r"_+", "_", name)  # collapse multiple underscores
        name = name.strip("_")
        return name


    def enrich(self) -> None:

        file_path = os.path.join(self.PROJECT_ROOT, f"third_party/FeaturePilot/dataset/se/{self.dataset}/augmented_budget{self.selection_budget}.csv")
        assert self.selection_budget is not None

        if os.path.exists(file_path):
            print(f"FeaturePilot augmentation already exists for dataset {self.dataset}. Skipping FeaturePilot execution.")
            df = pd.read_csv(file_path)

            # Normalize the column names.
            df.columns = df.columns.map(self._clean_column_name)

            # Check whether the new feature satisfy the selection budget.
            new_features = df.columns.difference(self.base_schema)
            drop_features = []
            if len(new_features) > self.selection_budget:
                drop_features = new_features[self.selection_budget:]
                print(f"FeaturePilot augmentation has {len(new_features)} new features, dropping {len(drop_features)} features to satisfy the selection budget of {self.selection_budget}.")

            df.drop(columns=drop_features, inplace=True)


            self.data_hot_aug, self.data_test_aug = \
                train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)
            self.data_hot_aug.reset_index(drop=True, inplace=True)
            self.data_test_aug.reset_index(drop=True, inplace=True)
            return

        command = (
            f"cd {self.PROJECT_ROOT}/third_party/FeaturePilot &&"
            f" ./run.sh se/{self.dataset} 10 {self.selection_budget} &&"
            f" cd -"
        )

        # Execute the command and capture output
        try:
            print(f"Executing FeaturePilot with command: {command}")
            result = subprocess.run(
                command,
                shell=True,  # Use shell to interpret command string
                check=True,  # Raise exception if command fails
            )
            print(f"FeaturePilot execution completed successfully")
            print(f"Output: {result.stdout}")
        except subprocess.CalledProcessError as e:
            print(f"Error executing FeaturePilot: {e}")
            print(f"Error output: {e.stderr}")

        df = pd.read_csv(file_path)

        # Check whether the new feature satisfy the selection budget.
        new_features = df.columns.difference(self.base_schema)
        drop_features = []
        if len(new_features) > self.selection_budget:
            drop_features = new_features[self.selection_budget:]
            print(f"FeaturePilot augmentation has {len(new_features)} new features, dropping {len(drop_features)} features to satisfy the selection budget of {self.selection_budget}.")

        df.drop(columns=drop_features, inplace=True)

        # Split using the same seed.
        self.data_hot_aug, self.data_test_aug = \
            train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)

        self.data_hot_aug.reset_index(drop=True, inplace=True)
        self.data_test_aug.reset_index(drop=True, inplace=True)
