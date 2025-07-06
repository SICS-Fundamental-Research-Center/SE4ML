#!/usr/bin/env python3

import subprocess
import os
import pandas as pd
from sklearn.model_selection import train_test_split

from .enricher_base import EnricherBase


class EnricherFeatAug(EnricherBase):

    def __init__(self, config: str) -> None:
        super().__init__(config=config)


    def enrich(self) -> None:

        file_path = os.path.join(self.PROJECT_ROOT, "third_party", "FeatAug", f"feataug_{self.dataset}.csv")
        if os.path.exists(file_path):
            print(f"FeatAug augmentation already exists for dataset {self.dataset}. Skipping FeatAug execution.")
            df = pd.read_csv(file_path)

            # Check whether the new feature satisfy the selection budget.
            new_features = df.columns.difference(self.base_schema)
            drop_features = []
            if len(new_features) > self.selection_budget:
                drop_features = new_features[self.selection_budget:]
                print(f"FeatAug augmentation has {len(new_features)} new features, dropping {len(drop_features)} features to satisfy the selection budget of {self.selection_budget}.")

            df.drop(columns=drop_features, inplace=True)


            self.data_hot_aug, self.data_test_aug = \
                train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)
            self.data_hot_aug.reset_index(drop=True, inplace=True)
            self.data_test_aug.reset_index(drop=True, inplace=True)
            return

        command = (
            f"cd {self.PROJECT_ROOT}/third_party/FeatAug &&"
            f" python exp/{self.dataset}.py"
            f" -m \'lr\' &&" 
            f" cd -"
        )

        # Execute the command and capture output
        try:
            print(f"Executing FeatAug with command: {command}")
            result = subprocess.run(
                command,
                shell=True,  # Use shell to interpret command string
                check=True,  # Raise exception if command fails
            )
            print(f"FeatAug execution completed successfully")
            print(f"Output: {result.stdout}")
        except subprocess.CalledProcessError as e:
            print(f"Error executing FeatAug: {e}")
            print(f"Error output: {e.stderr}")

        df = pd.read_csv(file_path)

        # Check whether the new feature satisfy the selection budget.
        new_features = df.columns.difference(self.base_schema)
        drop_features = []
        if len(new_features) > self.selection_budget:
            drop_features = new_features[self.selection_budget:]
            print(f"FeatAug augmentation has {len(new_features)} new features, dropping {len(drop_features)} features to satisfy the selection budget of {self.selection_budget}.")

        df.drop(columns=drop_features, inplace=True)

        # Split using the same seed.
        self.data_hot_aug, self.data_test_aug = \
            train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)

        self.data_hot_aug.reset_index(drop=True, inplace=True)
        self.data_test_aug.reset_index(drop=True, inplace=True)
