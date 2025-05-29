#!/usr/bin/env python3

import os
import pandas as pd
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

        # Generation phase
        self.selection_budget = self.config.get("SELECTION_BUDGET")
        self.aggregation_lower_bar = self.config.get("AGGREGATION_LOWER_BAR")
        self.sampling_temperature = self.config.get("SAMPLING_TEMPERATURE")
        self.prefiltering_epsilon = self.config.get("PREFIILTERING_EPSILON")
        self.n_random_forest_estimators = self.config.get("N_RANDOM_FOREST_ESTIMATORS")
        self.generation_tmp_home = os.path.join(self.data_home, "generation")
        self.ml_model_home = os.path.join(self.PROJECT_ROOT, "src/AutogluonModels")
        self.qualified_candidates = []
        self.qualified_aug_data = None

        # Selection phase
        self.random_forest_suggestion_budget = \
            self.config.get("RANDOM_FOREST_SUGGESTION_BUDGET")
        self.llm_suggestion_budget = \
            self.config.get("LLM_SUGGESTION_BUDGET")
        self.num_folds = self.config.get("NUM_FOLDS")
        self.max_sample_size = self.config.get("MAX_SAMPLE_SIZE")
        self.selection_tmp_home = os.path.join(self.data_home, "selection")
        self.loss_table = None


    def enrich(self) -> None:
        # self.feature_generation()
        self.feature_selection()


    def feature_generation(self) -> None:

        base_features = self.data_hot.columns.tolist()
        cand_features = []

        # Biased sampling.
        sampled_set = se_utils.sample_data_gen(
            hot_data=self.data_hot, 
            dataset_name=self.dataset,
            generation_tmp_home=self.generation_tmp_home,
            ml_model_home=self.ml_model_home,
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
            generation_tmp_home=self.generation_tmp_home,
            target=self.target,
            aggregation_lower_bar=self.aggregation_lower_bar,
            llm=self.llm_model,
            api_key=self.api_key,
            model_base_url=self.llm_model_base_url,
            random_seed=self.random_seed
        )
        (self.qualified_aug_data, agg_feats) = se_utils.transform(
            df=self.data_hot, feature_specs=agg_ops, 
            generation_tmp_home=self.generation_tmp_home
        )
        cand_features.extend(agg_feats)

        # Feature prefiltering.
        qualified_candidates = se_utils.perfilter(
            df=self.qualified_aug_data,
            base_features=base_features,
            cand_features=cand_features,
            target=self.target,
            selection_budget=self.selection_budget,
            epsilon=self.prefiltering_epsilon,
        )
        self.qualified_aug_data.drop(
            columns=list(set(cand_features) - set(qualified_candidates)), inplace=True)
        self.qualified_candidates = qualified_candidates
        if not os.path.exists(self.generation_tmp_home):
            os.makedirs(self.generation_tmp_home)
        self.qualified_aug_data.to_csv(
            os.path.join(self.generation_tmp_home, "qualified_aug_data.csv"), index=False
        )
        

    def feature_selection(self) -> None:

        # For testing, we can skip the generation phase once we have saved the intermediate data.
        if self.qualified_aug_data is None or len(self.qualified_candidates) == 0:
            logger.warning("No qualified candidates found. Try to load it from the disk.")
            self.qualified_aug_data = pd.read_csv(
                os.path.join(self.generation_tmp_home, "qualified_aug_data.csv")
            )
            self.qualified_candidates = list(
                set(self.qualified_aug_data.columns.tolist()) - set(self.data_hot.columns.tolist())
            )

        assert len(self.qualified_candidates) > self.selection_budget, (
            f"The number of qualified candidates {len(self.qualified_candidates)} "
            f"is less than the selection budget {self.selection_budget}."
        )

        base_feats, selected_feats, iter_num = self.data_hot.columns.tolist(), [], 0

        # Iteratively select features until the selection budget is met.
        while len(selected_feats) < self.selection_budget:

            sampled_set = se_utils.sample_data_sel(
                hot_data=self.qualified_aug_data,
                loss_table=self.loss_table,
                random_seed=self.random_seed,
                temperature=1,
                max_sample_size=self.max_sample_size, 
                iter_num=iter_num,
                selection_tmp_home=self.selection_tmp_home,
            )

            # TODO: Feature suggestion.
            suggested_feats = se_utils.feature_suggestion(
                iter_num=iter_num,
                data_sample=sampled_set,
                candidate_feats=self.qualified_candidates,
                target=self.target,
                meta_data_path=os.path.join(self.data_home, "meta.json"),
                random_seed=self.random_seed,
                n_random_forest_estimators=self.n_random_forest_estimators,
                random_forest_budget=self.random_forest_suggestion_budget,
                llm_budget=self.llm_suggestion_budget,
                llm=self.llm_model,
                api_key=self.api_key,
                model_base_url=self.llm_model_base_url,
                selection_tmp_home=self.selection_tmp_home
            )

            logger.info(
                f"Iteration {iter_num}: Suggested features: {suggested_feats}"
            )

            # TODO: Dataset split.

            # TODO: Monolithic selection.

            # For testing, we just eval the first round.
            break

            iter_num += 1
            


    
