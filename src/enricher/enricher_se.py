#!/usr/bin/env python3

import os
from .enricher_base import EnricherBase
from utils import se_utils, SEParams

class EnricherSE(EnricherBase):
    
    def __init__(self, config) -> None:
        super().__init__(config=config)

        """ Parameters """
        self.se_params = SEParams(config=config)

        # Generation phase
        self.qualified_candidates = []
        self.qualified_aug_data_hot = None
        self.qualified_aug_data_test = None

        # Selection phase
        self.loss_table = None


    def enrich(self) -> None:
        self.qualified_candidates, self.qualified_aug_data_hot, \
            self.qualified_aug_data_test = se_utils.generation(
                hot_data=self.data_hot,
                hot_binned_data=self.binned_data_hot,
                test_data=self.data_test,
                params=self.se_params
            )

        self.data_hot_aug, self.data_test_aug = se_utils.selection(
            qualified_aug_data_hot=self.qualified_aug_data_hot,
            qualified_aug_data_test=self.qualified_aug_data_test,
            base_feats=self.se_params.base_schema,
            selection_pool=self.qualified_candidates,
            params=self.se_params,
        )
