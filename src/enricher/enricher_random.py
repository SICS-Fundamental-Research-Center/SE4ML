#!/usr/bin/env python3

from .enricher_base import EnricherBase
import random


class EnricherRandom(EnricherBase):

    def __init__(self, config: str) -> None:
        super().__init__(config=config)
        random.seed(self.random_seed)


    def enrich(self) -> None:

        selection_pool = sorted(set(self.data_hot.columns) - set(self.base_schema))

        # Random selection.
        selected_features = random.sample(selection_pool, self.selection_budget)
        aug_schema = self.base_schema + selected_features

        # Projection
        self.data_hot_aug = self.data_hot[aug_schema]
        self.data_test_aug = self.data_test[aug_schema]



