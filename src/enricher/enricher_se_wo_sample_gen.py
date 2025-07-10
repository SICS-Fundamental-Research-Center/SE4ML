#!/usr/bin/env python3

from .enricher_base import EnricherBase
from utils import se_utils, SEParams, common
import logging
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

class EnricherSEwoSampleGen(EnricherBase):
    
    def __init__(self, config) -> None:
        config["ENABLE_ERROR_BASED_SAMPLING_GENERATION"] = False  # Disable sample generation phase
        super().__init__(config=config)

        """ Parameters """
        self.se_params = SEParams(config=config)

        # Generation phase
        self.qualified_candidates = []
        self.qualified_aug_data_hot = None
        self.qualified_aug_data_test = None

        # Selection phase
        self.loss_table = None

        # Enable binning models
        self.enable_binning_models = self.config.get("ENABLE_BINNING_MODELS", [])


    def data_init(self):
        super().data_preprocess()

        if self.ml_model in self.enable_binning_models:
            logger.info(f"Enabling binning for model '{self.ml_model}'")
            self.data = common.binning(
                data=self.data,
                params=self.se_params
            )
            
        # Split the data.
        self.data_hot, self.data_test = train_test_split(
            self.data, test_size=self.test_ratio, random_state=self.random_seed
        )

        self.data_hot.reset_index(drop=True, inplace=True)
        self.data_test.reset_index(drop=True, inplace=True)
        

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
            base_feats=self.se_params.base_schema,
            selection_pool=self.qualified_candidates,
            params=self.se_params,
        )
