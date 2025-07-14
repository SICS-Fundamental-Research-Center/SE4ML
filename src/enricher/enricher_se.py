#!/usr/bin/env python3

from .enricher_base import EnricherBase
from utils import se_utils, SEParams, common
import logging
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

class EnricherSE(EnricherBase):
    
    def __init__(self, config) -> None:
        super().__init__(config=config)

        """ Parameters """
        self.se_params = SEParams(config=config)

        # Generation phase
        self.qualified_candidates = []
        self.encoded_aug_data_hot = None
        self.encoded_aug_data_test = None

        # Selection phase
        self.loss_table = None

        # Enable binning models
        self.enable_binning_models = self.config.get("ENABLE_BINNING_MODELS", [])

        self.encoded_base_data, self.encoded_base_data_hot, \
            self.encoded_base_data_test = None, None, None

    def data_init(self):
        super().data_preprocess()

        self.encoded_base_data = self.data[self.base_schema].copy()
        self.encoded_base_data = common.encode_categorical(self.encoded_base_data)

        if self.ml_model in self.enable_binning_models:
            logger.info(f"Enabling binning for model '{self.ml_model}'")
            self.encoded_base_data = common.binning(
                data=self.encoded_base_data,
                params=self.se_params
            )

        # Split the base data.
        self.encoded_base_data_hot, self.encoded_base_data_test = train_test_split(
            self.encoded_base_data, test_size=self.test_ratio, random_state=self.random_seed
        )
        self.encoded_base_data_hot.reset_index(drop=True, inplace=True)
        self.encoded_base_data_test.reset_index(drop=True, inplace=True)

        # Split the data.
        self.data_hot, self.data_test = train_test_split(
            self.data, test_size=self.test_ratio, random_state=self.random_seed
        )
        self.data_hot.reset_index(drop=True, inplace=True)
        self.data_test.reset_index(drop=True, inplace=True)
        

    def enrich(self) -> None:
        self.qualified_candidates, self.encoded_aug_data_hot, \
            self.encoded_aug_data_test = se_utils.generation(
                data_hot=self.data_hot,
                data_test=self.data_test,  # TODO: The test data is only used for data population.
                encoded_base_data_hot=self.encoded_base_data_hot,
                params=self.se_params
            )

        self.data_hot_aug, self.data_test_aug = se_utils.selection(
            encoded_aug_data_hot=self.encoded_aug_data_hot,
            encoded_aug_data_test=self.encoded_aug_data_test,
            base_feats=self.se_params.base_schema,
            selection_pool=self.qualified_candidates,
            params=self.se_params,
        )
