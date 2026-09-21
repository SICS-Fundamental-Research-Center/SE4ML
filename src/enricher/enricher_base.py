#!/usr/bin/env python3

import os
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer
from autogluon.tabular import TabularPredictor
from pathlib import Path
import pandas as pd
import logging

from utils import common

logger = logging.getLogger(__name__)

class EnricherBase:
    
    def __init__(self, config: dict) -> None:

        self.config = config        
        
        self.dataset = self.config.get("DATASET")
        
        self.num_bins = self.config.get("NUM_BINS")
        self.val_len_ratio = self.config.get("VAL_LEN_RATIO")
        self.data_file = self.config.get("DATASET_POOL") \
                             .get(self.dataset) \
                             .get("DATA_FILE")
        self.target = self.config.get("DATASET_POOL") \
                                 .get(self.config.get("DATASET")) \
                                 .get("TARGET")
        self.pk = [self.config.get("DATASET_POOL") \
                   .get(self.dataset) \
                   .get("PK")]
        if self.pk[0] == "None":
            self.pk = []
        self.base_schema_mode = self.config.get("BASE_SCHEMA")
        self.base_schema = self.config.get("DATASET_POOL") \
                                      .get(self.dataset) \
                                      .get("BASE_SCHEMA_MODE_POOL") \
                                      .get(self.base_schema_mode)
        self.selection_budget = self.config.get("SELECTION_BUDGET")

        self.test_ratio = self.config.get("TEST_RATIO")
        self.valid_ratio = self.config.get("VALID_RATIO")
        assert 0 <= self.test_ratio <= 1, f"Invalid test ratio: {self.test_ratio}"
        assert 0 <= self.valid_ratio <= 1, f"Invalid valid ratio: {self.valid_ratio}"
        self.random_seed = self.config.get("RANDOM_SEED")
        self.eval_metric = self.config.get("EVAL_METRIC")
        self.ml_model = self.config.get("ML_MODEL")
        self.ml_model_shortname = self.config.get("ML_MODEL_POOL") \
                                             .get(self.ml_model) \
                                             .get("SHORTNAME")
        self.ml_model_config = self.config.get("ML_MODEL_POOL") \
                                          .get(self.ml_model) \
                                          .get("CONFIG")
        if self.ml_model_config is None:
            self.ml_model_config = {}


        self.PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
        self.data_home = os.path.join(self.PROJECT_ROOT, "data", self.dataset)
        self.data_path = os.path.join(self.data_home, self.data_file)
        self.model_home = os.path.join(self.PROJECT_ROOT, 
                                       "src/AutogluonModels", 
                                       self.dataset, 
                                       "eval", 
                                       self.ml_model)

        self.data, self.data_hot, self.data_test = None, None, None
        self.binned_data, self.binned_data_hot, self.binned_data_test = None, None, None
        self.data_hot_aug, self.data_test_aug = None, None
        self.pre_score, self.post_score = None, None

        self.discretizer = KBinsDiscretizer(n_bins=self.num_bins, encode="ordinal", strategy="quantile")

    def enrich(self) -> None:
        raise NotImplementedError("The method enrich() is not implemented.")

    
    def data_preprocess(self) -> None:
        def clean_column_name(name):
            name = name.strip()
            name = str(name).replace(" ", "_").replace("(", "_").replace(")", "_").replace("*", "star")
            name = re.sub(r"[ /\\\"\'%:(),-]", "_", name)
            name = re.sub(r"_+", "_", name)  # collapse multiple underscores
            name = name.strip("_")
            return name

        self.data = pd.read_csv(self.data_path, encoding="utf-8")

        self.data.columns = [clean_column_name(col) for col in self.data.columns]
        self.data = common.fillna(self.data)
        self.data.reset_index(drop=True, inplace=True)
        self.data[self.target] = self.data[self.target].astype("category")

    def data_init(self) -> None:
        self.data_preprocess()

        # Split the data.
        self.data_hot, self.data_test = train_test_split(
            self.data, test_size=self.test_ratio, random_state=self.random_seed
        )

        # R4.O2 knob: subsample the train relation only (test untouched); seeded.
        if self.config.get("TRAIN_SUBSAMPLE", 1.0) < 1.0:
            self.data_hot = self.data_hot.sample(
                frac=self.config["TRAIN_SUBSAMPLE"], random_state=self.random_seed
            )

        # # Inject noises to the training data.
        # noise_ratio = 0.2
        # ext_feat_ratio = 0.5
        # non_base_columns = [col for col in self.data_hot.columns if col not in self.base_schema]
        # for col in non_base_columns:
        #     if np.random.random() >= ext_feat_ratio:
        #         continue
        #     mask = np.random.random(len(self.data_hot)) < noise_ratio
        #     if pd.api.types.is_numeric_dtype(self.data_hot[col]):
        #         self.data_hot.loc[mask, col] = 0
        #     else:
        #         self.data_hot.loc[mask, col] = "0"


        self.data_hot.reset_index(drop=True, inplace=True)
        self.data_test.reset_index(drop=True, inplace=True)

    def eval(self, 
             data_hot: pd.DataFrame, 
             data_test: pd.DataFrame,
             method: str,
             tag: str) -> float:
        assert data_hot is not None, "training data is None."
        assert data_test is not None, "test data is None."
        assert self.target in data_hot.columns, f"Target {self.target} not in data_hot columns."

        if self.config.get("ENABLE_HPO"):
            predictor = TabularPredictor(
                label=self.target, 
                eval_metric=self.eval_metric,
                path=os.path.join(self.model_home, method, tag),
                verbosity=0).fit(
                    train_data=data_hot,
                    hyperparameters={self.ml_model_shortname: self.ml_model_config["std"]},
                    presets="best_quality")
            return predictor.evaluate(data=data_test)[self.eval_metric]
        else:
            predictor = TabularPredictor(
                label=self.target, 
                eval_metric=self.eval_metric,
                path=os.path.join(self.model_home, method, tag),
                verbosity=0).fit(
                    train_data=data_hot,
                    hyperparameters={self.ml_model_shortname: self.ml_model_config["std"]})
            return predictor.evaluate(data=data_test)[self.eval_metric]

    def pre_eval(self, method) ->float:
        if len(self.base_schema) == 1:
            # Empty feature.
            logger.warning("Base schema is empty, skip the pre-eval")
            self.pre_score = 0
            return self.pre_score
        
        eval_schema = self.base_schema.copy()
        for k in self.pk:
            # assert k in eval_schema, f"Primary key {k} not in evaluation schema."
            if k in eval_schema:
                eval_schema.remove(k)
        self.pre_score = self.eval(self.data_hot[eval_schema], 
                                   self.data_test[eval_schema], method, "pre")
        return self.pre_score

    def post_eval(self, method) -> float:
        eval_schema = self.data_hot_aug.columns.tolist().copy()
        for k in self.pk:
            # assert k in eval_schema, f"Primary key {k} not in evaluation schema."
            if k in eval_schema:
                eval_schema.remove(k)
        if 'id' in eval_schema:
            eval_schema.remove('id')
        self.post_score = self.eval(self.data_hot_aug[eval_schema], 
                                    self.data_test_aug[eval_schema], 
                                    method, "post")
        return self.post_score

    def report(self) -> None:
        assert self.pre_score is not None and self.post_score is not None, \
            f"Pre evaluation score: {self.pre_score} or post evaluation score: {self.post_score} is None."
        
        improvement = (self.post_score - self.pre_score) * 100
        logger.info(
            f"Pre-{self.eval_metric}: {self.pre_score:.4f}, "
            f"Post-{self.eval_metric}: {self.post_score:.4f}, "
            f"Improvement for model {self.ml_model} with "
            f"dataset {self.dataset} is {improvement:.4f}% "
        )
