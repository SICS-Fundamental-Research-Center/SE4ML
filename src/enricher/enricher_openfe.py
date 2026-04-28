#!/usr/bin/env python3

import logging
import os
from .enricher_base import EnricherBase
from openfe import OpenFE, tree_to_formula, transform
from utils.openfe_utils import get_openfe_operators_string

logger = logging.getLogger(__name__)

class EnricherOpenFE(EnricherBase):
    
    def __init__(self, config: str) -> None:
        super().__init__(config=config)
        self.ofe = OpenFE()

        """ Parameters """
        self.n_jobs = 1

    def enrich(self) -> None:
        assert self.data_hot is not None, "data_hot is None. Please call data_init() first."
        assert self.data_test is not None, "data_test is None. Please call data_init() first."
        assert self.target in self.data_hot.columns, f"Target {self.target} not in data_hot columns."

        """
        Adding following lines to ensure that the openfe is only applied to the base schema instead of the entire dataset.
        """

        if len(self.base_schema) > 1:  
            # In this case, the data schema is not empty (contains at least one feature besides the target).
            # Project the data_hot and data_test to the base schema.
            self.data_hot = self.data_hot[self.base_schema]
            self.data_test = self.data_test[self.base_schema]

        train_x = self.data_hot.drop(columns=[self.target])
        train_y = self.data_hot[self.target]

        self.ofe.fit(data=train_x, label=train_y, n_jobs=self.n_jobs)

        # Display the finally selected features and their operators
        selected_features = self.ofe.new_features_list[:self.selection_budget]
        logger.info(f"\n{'='*70}")
        logger.info(f"OpenFE: Selected {len(selected_features)} features (selection_budget={self.selection_budget})")
        logger.info(f"{'='*70}")

        for i, feature in enumerate(selected_features, 1):
            formula = tree_to_formula(feature)
            input_features = list(set(feature.get_fnode()))
            logger.info(f"\nFeature {i}:")
            logger.info(f"  Formula: {formula}")
            logger.info(f"  Input features: {input_features}")

        # Also print the full operator summary
        operator_summary = get_openfe_operators_string(selected_features)
        logger.info(f"\n{operator_summary}")

        # Export operators to file
        output_dir = "openfe_ops"
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"{self.dataset}_{self.base_schema_mode}_{self.selection_budget}.txt")

        with open(output_file, "w") as f:
            f.write(f"OpenFE: Selected {len(selected_features)} features (selection_budget={self.selection_budget})\n")
            f.write(f"Dataset: {self.dataset}\n")
            f.write(f"Base schema mode: {self.base_schema_mode}\n")
            f.write(f"{'='*70}\n\n")

            for i, feature in enumerate(selected_features, 1):
                formula = tree_to_formula(feature)
                input_features = list(set(feature.get_fnode()))
                f.write(f"Feature {i}:\n")
                f.write(f"  Formula: {formula}\n")
                f.write(f"  Input features: {input_features}\n\n")

            f.write(f"\n{operator_summary}\n")

        logger.info(f"OpenFE operators exported to: {output_file}")

        self.data_hot_aug, self.data_test_aug = \
            transform(self.data_hot, self.data_test,
                      self.ofe.new_features_list[:self.selection_budget], 
                      n_jobs=self.n_jobs)
        