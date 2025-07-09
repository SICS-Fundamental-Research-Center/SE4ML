#!/usr/bin/env python3

from .enricher_base import EnricherBase
from utils import se_utils, SEParams
import logging
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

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

        # Enable binning models
        self.enable_binning_models = self.config.get("ENABLE_BINNING_MODELS", [])


    def data_init(self):
        super().data_preprocess()

        if self.ml_model in self.enable_binning_models:
            logger.info(f"Enabling binning for model '{self.ml_model}'")

            numeric_features = list(self.data.select_dtypes(include=["number"]))
            if self.target in numeric_features:
                numeric_features.remove(self.target)
            for k in self.pk:
                if k in numeric_features:
                    numeric_features.remove(k)

            if numeric_features:
                # Standardization
                scaler = StandardScaler()
                self.data[numeric_features] = scaler.fit_transform(self.data[numeric_features])

                # Adaptive binning based on unique values and skewness
                for col in numeric_features:
                    unique_vals = self.data[col].nunique()
                    skew = self.data[col].skew()

                    if unique_vals <= self.num_bins:
                        logger.info(f"Skipping binning for '{col}' due to low unique value count ({unique_vals}).")
                        continue

                    if abs(skew) < 0.5:
                        bin_count = int(self.num_bins * 0.5)
                    elif abs(skew) < 1.5:
                        bin_count = int(self.num_bins * 0.7)
                    else:
                        bin_count = self.num_bins

                    try:
                        discretizer = KBinsDiscretizer(n_bins=bin_count, encode='ordinal', strategy='quantile')
                        binned = discretizer.fit_transform(self.data[[col]]).astype(int).flatten()
                        self.data[col] = binned
                        logger.info(f"Binned feature '{col}' updated in-place (bins={bin_count}, skew={skew:.2f})")
                    except Exception as e:
                        logger.warning(f"Binning failed for feature '{col}': {e}")
                        raise e
            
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
