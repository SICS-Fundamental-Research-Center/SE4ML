#!/usr/bin/env python3

import os
from sklearn.model_selection import train_test_split
from .enricher_base import EnricherBase
from autotda.autofeat_class import TDA
import logging
import pandas as pd

logger = logging.getLogger(__name__)


class EnricherAutoFeat(EnricherBase):
    
    def __init__(self, config: str) -> None:
        super().__init__(config=config)

        self.baseline = self.config.get("BASELINE")

        self.tda = TDA(repository_location=os.path.join(self.PROJECT_ROOT, "data", "autofeat"))
        self.base_table = self.config.get("DATASET_POOL") \
                                     .get(self.config.get("DATASET")) \
                                     .get("AUTOFEAT_BASE_TABLE")


        self.tda.set_base_table(base_table=os.path.join(self.dataset, self.base_table), target_column=self.target)
        self.tda.set_dataset_repository(dataset_repository=[f"{self.dataset}"])


    def enrich(self) -> None:
        
        # Check whether the data has existed.
        if os.path.exists(f"autofeat_cache/autofeat_{self.dataset}_{self.baseline}_{self.selection_budget}.csv"):
            logger.info(f"Data already exists in autofeat_cache for {self.dataset}, skipping enrichment.")
            self.data_hot_aug = pd.read_csv(f"autofeat_cache/autofeat_{self.dataset}_{self.baseline}_{self.selection_budget}_train.csv")
            self.data_test_aug = pd.read_csv(f"autofeat_cache/autofeat_{self.dataset}_{self.baseline}_{self.selection_budget}_test.csv")
            return


        self.tda.augment_dataset()
        num_trees = len(self.tda.trees)

        """ Get the best result. """
        # best_result = self.tda.get_best_result()
        # best_tree = best_result.tree.id
        # logger.info(best_result)

        # df = self.tda.materialise_join_tree(best_tree)

        # logger.info(f"Selected Tree {best_tree} with {len(df.columns)} features.")
                
        # # Split using the same seed.
        # self.data_hot_aug, self.data_test_aug = \
        #     train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)

        # self.data_hot_aug.reset_index(drop=True, inplace=True)
        # self.data_test_aug.reset_index(drop=True, inplace=True)

        # return

        for i in range(num_trees):
            feats = self.tda.trees[i].features
            if len(feats) - len(self.base_schema) > self.selection_budget:
                assert i > 0, f"Invalid selection: i={i}, budget={self.selection_budget}, get:{len(feats)}. "

                logger.info(f"Selected Tree {i-1} with {len(self.tda.trees[i-1].features)} features.")
                logger.info(f"Selected Features: {self.tda.trees[i-1].features}")

                # Materialize the join tree
                # !!!!!! Modify the source code: autofeat.materialise_join_tree -> tree_functions.materialise_join_tree: Added the target column.
                df = self.tda.materialise_join_tree(i-1)
                df.to_csv(f"autofeat_cache/autofeat_{self.dataset}_{self.baseline}_{self.selection_budget}.csv", index=False)

                new_cols = []
                for col in df.columns:
                    spl = col.split(".csv.")
                    if len(spl) > 1:
                        new_name = spl[1]
                        if new_name in new_cols:
                            logger.warning(f"Duplicate column name detected: {col}. Renaming to avoid conflict.")
                            new_name = f"{new_name}_x"
                        new_cols.append(new_name)
                    else:
                        new_cols.append(col)
                df.columns = new_cols

                # Split using the same seed.
                self.data_hot_aug, self.data_test_aug = \
                    train_test_split(df, test_size=self.test_ratio, random_state=self.random_seed)

                self.data_hot_aug.reset_index(drop=True, inplace=True)
                self.data_test_aug.reset_index(drop=True, inplace=True)
                self.data_hot_aug.to_csv(f"autofeat_cache/autofeat_{self.dataset}_{self.baseline}_{self.selection_budget}_train.csv", index=False)
                self.data_test_aug.to_csv(f"autofeat_cache/autofeat_{self.dataset}_{self.baseline}_{self.selection_budget}_test.csv", index=False)

                break
            

