#!/usr/bin/env python3

import subprocess
import os
import pandas as pd
from sklearn.model_selection import train_test_split

from .enricher_base import EnricherBase


class EnricherMTR(EnricherBase):

    def __init__(self, config: str) -> None:
        super().__init__(config=config)


    def enrich(self) -> None:

        train_file_path = os.path.join(self.PROJECT_ROOT, "third_party", "MTR", f"{self.dataset}_train_eval_full_output.csv")
        test_file_path = os.path.join(self.PROJECT_ROOT, "third_party", "MTR", f"{self.dataset}_test_eval_full_output.csv")
        val_file_path = os.path.join(self.PROJECT_ROOT, "third_party", "MTR", f"{self.dataset}_val_eval_full_output.csv")

        if not os.path.exists(train_file_path):
            command = (
                f"cd {self.PROJECT_ROOT}/third_party/MTR &&"
                f" python main.py"
                f" train_mode=supervised" 
                f" data={self.dataset}"
                f" model=fttrans/mask_token"
                f" seed=\"range(42,43)\""
                f" model.params.mask_ratio=0.3"
                f" model.params.bias_after_mask=false"
                f" -m &&"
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

        assert os.path.exists(train_file_path), f"Train file {train_file_path} does not exist."
        assert os.path.exists(test_file_path), f"Test file {test_file_path} does not exist."
        assert os.path.exists(val_file_path), f"Validation file {val_file_path} does not exist."

        train_df = pd.read_csv(train_file_path)
        test_df = pd.read_csv(test_file_path)
        val_df = pd.read_csv(val_file_path)
        df = pd.concat([train_df, test_df, val_df], axis=0, ignore_index=True)

        df["target"] = df["target"].astype("category")
        df["target"] = df["target"].cat.codes
        df["target"] = df["target"].astype("category")

        # Rename the target col
        df.rename(columns={"target": self.target}, inplace=True)

        # Split using the same seed.
        self.data_hot_aug, self.data_test_aug = \
            train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)

        self.data_hot_aug.reset_index(drop=True, inplace=True)
        self.data_test_aug.reset_index(drop=True, inplace=True)
