#!/usr/bin/env python3

import os
import yaml
import json
import logging
from .enricher_base import EnricherBase
from utils import se_utils

logger = logging.getLogger(__name__)

class EnricherSE(EnricherBase):
    
    def __init__(self, config_path: str) -> None:
        super().__init__(config_path=config_path)

        """ Parameters """
        self.config_path = config_path
        with open(self.config_path, "r") as config_file:
            self.config = yaml.safe_load(config_file)
        self.selection_budget = self.config.get("SELECTION_BUDGET")
        self.prefiltering_epsilon = self.config.get("PREFIILTERING_EPSILON")
        self.sampling_temperature = self.config.get("SAMPLING_TEMPERATURE")
        self.aggregation_lower_bar = self.config.get("AGGREGATION_LOWER_BAR")
        self.llm_model = self.config.get("LLM_MODEL")
        self.llm_model_base_url = self.config.get("LLM_MODEL_POOL") \
                                             .get(self.llm_model) \
                                             .get("BASE_URL")
        self.api_key_envir = self.config.get("LLM_MODEL_POOL") \
                                        .get(self.llm_model) \
                                        .get("API_KEY_ENVIR")
        self.api_key = os.environ.get(self.api_key_envir)
        assert self.api_key is not None, f"Environment variable {self.api_key_envir} not set."

        self.ml_model_shortname_dict = {
            "XGBoost": "XGB",
        }

        self.qualified_candidates = []
        self.qualified_aug_data = None


    def enrich(self) -> None:
        self.feature_generation()
        self.feature_selection()


    def feature_generation(self) -> None:
        generation_tmp_home = os.path.join(self.data_home, "generation")
        ml_model_home = os.path.join(self.PROJECT_ROOT, "src/AutogluonModels")

        base_features = self.data_hot.columns.tolist()
        cand_features = []

        # Biased sampling.
        sampled_set = se_utils.sample_data_gen(
            hot_data=self.data_hot, 
            dataset_name=self.dataset,
            generation_tmp_home=generation_tmp_home,
            ml_model_home=ml_model_home,
            eval_metric=self.eval_metric, 
            target=self.target, 
            ml_model=self.ml_model,
            ml_model_shortname=self.ml_model_shortname_dict.get(self.ml_model),
            temperature=self.sampling_temperature, 
            random_seed=self.random_seed
        )

        # TODO: External feature extraction.

        # Feature aggregation.
        agg_ops = se_utils.get_aggregation_operators(
            meta_data_path=os.path.join(self.data_home, "meta.json"),
            sampled_data=sampled_set,
            generation_tmp_home=generation_tmp_home,
            target=self.target,
            aggregation_lower_bar=self.aggregation_lower_bar,
            llm=self.llm_model,
            api_key=self.api_key,
            model_base_url=self.llm_model_base_url
        )
        (self.qualified_aggregated_data, agg_feats) = se_utils.transform(
            df=self.data_hot, feature_specs=agg_ops, 
            generation_tmp_home=generation_tmp_home
        )
        cand_features.extend(agg_feats)

        # Feature prefiltering.
        qualified_candidates = se_utils.perfilter(
            df=self.qualified_aggregated_data,
            base_features=base_features,
            cand_features=cand_features,
            target=self.target,
            selection_budget=self.selection_budget,
            epsilon=self.prefiltering_epsilon,
        )
        self.qualified_aggregated_data.drop(
            columns=list(set(cand_features) - set(qualified_candidates)), inplace=True)
        self.qualified_candidates = qualified_candidates
        

    def feature_selection(self) -> None:
        assert len(self.qualified_candidates) > self.selection_budget, (
            f"The number of qualified candidates {len(self.qualified_candidates)} "
            f"is less than the selection budget {self.selection_budget}."
        )


    def data_population(self) -> None:
        pass

    
