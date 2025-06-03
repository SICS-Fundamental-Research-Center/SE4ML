#!/usr/bin/env python3

import os
import pandas as pd
import yaml
import json
import logging
from .enricher_base import EnricherBase
from utils import se_utils, SEParams

logger = logging.getLogger(__name__)

class EnricherSE(EnricherBase):
    
    def __init__(self, config_path: str) -> None:
        super().__init__(config_path=config_path)

        """ Parameters """
        self.se_params = SEParams(config_path=config_path)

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
                test_data=self.data_test,
                params=self.se_params
            )

        self.data_hot_aug, self.data_test_aug = se_utils.selection(
            qualified_aug_data_hot=self.qualified_aug_data_hot,
            qualified_aug_data_test=self.qualified_aug_data_test,
            base_feats=self.data_hot.columns.tolist(),
            selection_pool=self.qualified_candidates,
            params=self.se_params,
        )

