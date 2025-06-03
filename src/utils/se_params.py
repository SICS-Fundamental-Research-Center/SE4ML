#!/usr/bin/env python3

import os
import yaml
from pathlib import Path


class SEParams:

    def __init__(self, config_path: str) -> None:
        with open(config_path, "r") as config_file:
            self.config = yaml.safe_load(config_file)
        
        """
        Runtime parameters for SE4ML.
        """
        # Common parameters.
        self.PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
        self.random_seed = self.config.get("RANDOM_SEED")
        
        # Dataset parameters.
        self.dataset_name = self.config.get("DATASET")
        self.data_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("DATA_FILE")
        self.metadata_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("METADATA_FILE")
        self.data_home = os.path.join(self.PROJECT_ROOT, "data", self.dataset_name)
        self.dataset_path = os.path.join(self.data_home, self.data_file)
        self.metadata_path = os.path.join(self.data_home, self.metadata_file)
        self.target = self.config.get("DATASET_POOL") \
                                 .get(self.dataset_name) \
                                 .get("Target")

        # LLM parameters.
        self.llm_model = self.config.get("LLM_MODEL")
        self.llm_api_key_envir = self.config.get("LLM_MODEL_POOL") \
                                            .get(self.llm_model) \
                                            .get("API_KEY_ENVIR")
        self.llm_api_key = os.environ.get(self.llm_api_key_envir)
        self.llm_base_url = self.config.get("LLM_MODEL_POOL") \
                                       .get(self.llm_model) \
                                       .get("BASE_URL")

        # ML parameters.
        self.ml_model_home = os.path.join(self.PROJECT_ROOT, "src/AutogluonModels")
        self.n_random_forest_estimators = self.config.get("N_RANDOM_FOREST_ESTIMATORS")
        self.test_ratio = self.config.get("TRAIN_RATIO")   # test / (train + test)
        self.valid_ratio = self.config.get("VALID_RATIO")  # valid / train
        self.eval_metric = self.config.get("EVAL_METRIC")
        self.num_folds = self.config.get("NUM_FOLDS")
        self.ml_model = self.config.get("ML_MODEL")
        self.ml_model_shortname = self.config.get("ML_MODEL_POOL") \
                                             .get(self.ml_model) \
                                             .get("SHORTNAME")

        # Generation parameters.
        self.generation_home = os.path.join(self.data_home, "generation")
        self.gen_sampling_temperature = self.config.get("GEN_SAMPLING_TEMPERATURE")
        self.prefiltering_epsilon = self.config.get("PREFILTERING_EPSILON")
        self.aggregation_lower_bar = self.config.get("AGGREGATION_LOWER_BAR")
        self.selection_budget = self.config.get("SELECTION_BUDGET")

        self.gen_sampled_data_file = os.path.join(
            self.generation_home, (
            f"sampled_{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}.csv"
        ))
        self.gen_sampling_ml_model_path = os.path.join(
            self.ml_model_home,
            self.dataset_name, 
            "generation", (
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}"
        ))
        self.gen_agg_ops_file = os.path.join(
            self.generation_home, (
            f"agg_operations_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}.json"
        ))
        self.gen_agg_data_name = os.path.join(
            self.generation_home, (
            f"agg_data_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}"
        ))
        self.gen_prefiltering_file = os.path.join(
            self.generation_home, (
            f"prefilter_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.prefiltering_epsilon}_{self.selection_budget}.json"
        ))
        self.gen_qualified_hot_data_file = os.path.join(
            self.generation_home, (
            f"qualified_aug_hot_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.prefiltering_epsilon}_{self.selection_budget}.csv"
        ))
        self.gen_qualified_test_data_file = os.path.join(
            self.generation_home, (
            f"qualified_aug_test_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.prefiltering_epsilon}_{self.selection_budget}.csv"
        ))

        # Selection parameters.
        self.selection_home = os.path.join(self.data_home, "selection")
        self.rf_suggestion_budget = self.config.get("RANDOM_FOREST_SUGGESTION_BUDGET")
        self.llm_suggestion_budget = self.config.get("LLM_SUGGESTION_BUDGET")
        self.sel_max_sample_size = self.config.get("SEL_MAX_SAMPLE_SIZE")

        self.sel_sample_name = os.path.join(
            self.selection_home, (
            f"sel_sample_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}"
        ))
        self.sel_llm_suggestion_name = os.path.join(
            self.selection_home, (
            f"sel_llm_suggestion_"
            f"{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.llm_suggestion_budget}"
        ))
        self.sel_rf_suggestion_name = os.path.join(
            self.selection_home, (
            f"sel_rf_suggestion_"
            f"{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}"
        ))
        self.sel_eval_model_name = os.path.join(
            self.ml_model_home, 
            self.dataset_name,
            "selection", (
            f"{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}_"
            f"{self.llm_suggestion_budget}"
        ))
        self.sel_data_hot_aug = os.path.join(
            self.selection_home, (
            f"data_hot_aug_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}_"
            f"{self.llm_suggestion_budget}.csv"
        ))
        self.sel_data_test_aug = os.path.join(
            self.selection_home, (
            f"data_test_aug_{self.llm_model}_{self.aggregation_lower_bar}_"
            f"{self.ml_model}_{self.eval_metric}_"
            f"{self.gen_sampling_temperature}_{self.random_seed}_"
            f"{self.sel_max_sample_size}_{self.rf_suggestion_budget}_"
            f"{self.llm_suggestion_budget}.csv"
        ))

