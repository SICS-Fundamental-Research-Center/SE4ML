#!/usr/bin/env python3

from .enricher_base import EnricherBase
from openfe import OpenFE, tree_to_formula, transform

class EnricherOpenFE(EnricherBase):
    
    def __init__(self, config: str) -> None:
        super().__init__(config=config)
        self.ofe = OpenFE()

        """ Parameters """
        self.n_jobs = 64

    def enrich(self) -> None:
        assert self.data_hot is not None, "data_hot is None. Please call data_init() first."
        assert self.data_test is not None, "data_test is None. Please call data_init() first."
        assert self.target in self.data_hot.columns, f"Target {self.target} not in data_hot columns."

        """
        Adding following lines to ensure that the openfe is only applied to the base schema instead of the entire dataset.
        """
        # # Projection
        # self.data_hot = self.data_hot[self.base_schema]
        # self.data_test = self.data_test[self.base_schema]

        # columns_to_drop = list(set(self.data_hot.columns) - set(self.base_schema))

        train_x = self.data_hot.drop(columns=[self.target])
        train_y = self.data_hot[self.target]

        self.ofe.fit(data=train_x, label=train_y, n_jobs=self.n_jobs)

        # self.data_hot_aug, self.data_test_aug = \
        #     transform(self.data_hot, self.data_test,
        #               self.ofe.new_features_list[:self.selection_budget], 
        #               n_jobs=self.n_jobs)
        
        # For test.
        self.data_hot_aug, self.data_test_aug = \
            transform(self.data_hot, self.data_test,
                      self.ofe.new_features_list[:200], 
                      n_jobs=self.n_jobs)

        # Save the new features.
        self.data_hot_aug.reset_index(drop=True, inplace=True)
        self.data_test_aug.reset_index(drop=True, inplace=True)
        self.data_hot_aug.to_csv(f"{self.dataset}_train_openfe.csv", index=False)
        self.data_test_aug.to_csv(f"{self.dataset}_test_openfe.csv", index=False)
        
        """
        Adding following lines to ensure that the openfe is only applied to the base schema instead of the entire dataset.
        """
        # # Drop columns that are not in the base schema
        # self.data_hot_aug.drop(columns=columns_to_drop, inplace=True, errors='ignore')
        # self.data_test_aug.drop(columns=columns_to_drop, inplace=True, errors='ignore')

        # print(self.data_hot_aug.columns.tolist())