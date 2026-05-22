#!/usr/bin/env python3

import os
from pathlib import Path


class SEParams:

    def __init__(self, config: dict) -> None:
        self.config = config
        
        """
        Runtime parameters for SE4ML.
        """
        # Common parameters.
        self.PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
        self.random_seed = self.config.get("RANDOM_SEED")
        self.enable_hpo = self.config.get("ENABLE_HPO")

        # Ablation parameters.
        self.enable_error_based_sampling_generation = self.config.get("ENABLE_ERROR_BASED_SAMPLING_GENERATION")
        self.enable_error_based_sampling_selection = self.config.get("ENABLE_ERROR_BASED_SAMPLING_SELECTION")
        self.enable_llm_suggestion = self.config.get("ENABLE_LLM_SUGGESTION")
        self.enable_rf_suggestion = self.config.get("ENABLE_RF_SUGGESTION")
        self.enable_extraction = self.config.get("ENABLE_EXTRACTION")
        self.enable_aggregation = self.config.get("ENABLE_AGGREGATION")
        self.enable_llm_aggregation = self.config.get("ENABLE_LLM_AGGREGATION")
        self.enable_expert_aggregation = self.config.get("ENABLE_EXPERT_AGGREGATION")
        self.enable_generation_phase = self.config.get("ENABLE_GENERATION_PHASE")
        self.enable_selection_phase = self.config.get("ENABLE_SELECTION_PHASE")
        self.enable_data_sampling = self.config.get("ENABLE_DATA_SAMPLING")
        self.enable_data_rand_sampling = self.config.get("ENABLE_DATA_RAND_SAMPLING")
        
        # Dataset parameters.
        self.dataset_name = self.config.get("DATASET")
        self.num_bins = self.config.get("NUM_BINS")
        self.val_len_ratio = self.config.get("VAL_LEN_RATIO")
        self.data_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("DATA_FILE")
        self.meta_data_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("META_DATA_FILE")
        self.meta_attr_file = self.config.get("DATASET_POOL") \
                                    .get(self.dataset_name) \
                                    .get("META_ATTR_FILE")
        self.data_home = os.path.join(self.PROJECT_ROOT, "data", self.dataset_name)
        self.dataset_path = os.path.join(self.data_home, self.data_file)
        self.metadata_path = os.path.join(self.data_home, self.meta_data_file)
        self.meta_attr_path = os.path.join(self.data_home, self.meta_attr_file)
        self.target = self.config.get("DATASET_POOL") \
                                 .get(self.dataset_name) \
                                 .get("TARGET")
        self.base_schema_mode = self.config.get("BASE_SCHEMA")
        self.base_schema = self.config.get("DATASET_POOL") \
                                      .get(self.dataset_name) \
                                      .get("BASE_SCHEMA_MODE_POOL") \
                                      .get(self.base_schema_mode)
        self.pk = [self.config.get("DATASET_POOL") \
                   .get(self.dataset_name) \
                   .get("PK")]
        if self.pk[0] == "None":
            self.pk = []
        self.quantile_threshold = self.config.get("DATASET_POOL") \
                                             .get(self.dataset_name) \
                                             .get("QUANTILE_THRESHOLD")
        
        self.lasso_max_iter = self.config.get("DATASET_POOL") \
                                         .get(self.dataset_name) \
                                         .get("LASSO_MAX_ITER")

        self.max_llm_sample = self.config.get("DATASET_POOL") \
                                         .get(self.dataset_name) \
                                         .get("MAX_LLM_SAMPLE")

        # LLM parameters.
        self.llm_model = self.config.get("LLM_MODEL")
        self.llm_api_key_envir = self.config.get("LLM_MODEL_POOL") \
                                            .get(self.llm_model) \
                                            .get("API_KEY_ENVIR")
        self.llm_api_key = os.environ.get(self.llm_api_key_envir) if self.llm_api_key_envir != "EMPTY" else "EMPTY"
        self.llm_base_url = self.config.get("LLM_MODEL_POOL") \
                                       .get(self.llm_model) \
                                       .get("BASE_URL")
        self.llm_path = self.config.get("LLM_MODEL_POOL") \
                                   .get(self.llm_model) \
                                   .get("MODEL_PATH")

        # ML parameters.
        self.ml_model_home = os.path.join(self.PROJECT_ROOT, "src/AutogluonModels")
        self.test_ratio = self.config.get("TRAIN_RATIO")   # test / (train + test)
        self.valid_ratio = self.config.get("VALID_RATIO")  # valid / train
        self.eval_metric = self.config.get("EVAL_METRIC")
        self.num_folds = self.config.get("NUM_FOLDS")
        self.ml_model = self.config.get("ML_MODEL")
        self.ml_model_shortname = self.config.get("ML_MODEL_POOL") \
                                             .get(self.ml_model) \
                                             .get("SHORTNAME")
        self.ml_model_config = self.config.get("ML_MODEL_POOL") \
                                          .get(self.ml_model) \
                                          .get("CONFIG")
        if self.ml_model_config is None:
            self.ml_model_config = {}

        self.max_sample_size = self.config.get("MAX_SAMPLE_SIZE")
        self.cmi_sample_size = self.config.get("CMI_SAMPLE_SIZE")
        self.enable_binning_models = self.config.get("ENABLE_BINNING_MODELS")

        # Generation parameters.
        self.generation_home = os.path.join(self.data_home, "generation")
        self.gen_sampling_temperature = self.config.get("GEN_SAMPLING_TEMPERATURE")
        self.prefiltering_epsilon = self.config.get("PREFILTERING_EPSILON")
        self.aggregation_lower_bar = self.config.get("AGGREGATION_LOWER_BAR")
        self.selection_budget = self.config.get("SELECTION_BUDGET")
        self.null_test_time, self.null_satisfying_time = self.config.get("NULL_TEST_SCALE")
        self.null_test_threshold = self.config.get("NULL_TEST_THRESHOLD")

        # Selection parameters.
        self.selection_home = os.path.join(self.data_home, "selection")
        self.rf_suggestion_budget = self.config.get("RANDOM_FOREST_SUGGESTION_BUDGET")
        self.llm_suggestion_budget = self.config.get("LLM_SUGGESTION_BUDGET")


        hpo_status = "enableHPO" if self.enable_hpo else "disableHPO"
        self.signature = (
            f"{hpo_status}_{self.num_bins}_{self.base_schema_mode}_{self.dataset_name}_"
            f"{self.llm_model}_{self.null_test_threshold}_{self.num_bins}_"
            f"{self.ml_model_shortname}_{self.eval_metric}_"
            f"{self.test_ratio}_{self.valid_ratio}_{self.num_folds}_"
            f"{self.gen_sampling_temperature}_{self.prefiltering_epsilon}_"
            f"{self.aggregation_lower_bar}_{self.selection_budget}_"
            f"{self.rf_suggestion_budget}_{self.llm_suggestion_budget}_"
            f"{self.max_sample_size}_{self.cmi_sample_size}_{self.random_seed}_"
            f"{self.enable_error_based_sampling_generation}_"
            f"{self.enable_error_based_sampling_selection}_"
            f"{self.enable_llm_suggestion}_"
            f"{self.enable_rf_suggestion}_"
            f"{self.enable_extraction}_"
            f"{self.enable_aggregation}_"
            f"{self.quantile_threshold}_"
            f"{self.lasso_max_iter}_"
            f"{self.max_llm_sample}"
        )


        self.gen_sampled_data_file = os.path.join(
            self.generation_home, 
            f"sampled_{self.signature}.csv"
        )
        self.gen_ext_feat_file = os.path.join(
            self.generation_home, 
            f"external_features_{self.signature}.json"
        )
        self.gen_sampled_binned_data_file = os.path.join(
            self.generation_home, 
            f"sampled_binned_{self.signature}.csv"
        )
        self.gen_sampling_ml_model_path = os.path.join(
            self.ml_model_home,
            self.dataset_name, 
            "generation", 
            self.signature
        )
        self.gen_agg_ops_file = os.path.join(
            self.generation_home, 
            f"agg_operations.json"
            # f"agg_operations_{self.signature}.json"
        )
        self.gen_agg_data_name = os.path.join(
            self.generation_home, 
            f"agg_data"
            # f"agg_data_{self.signature}"
        )
        self.gen_prefiltering_file = os.path.join(
            self.generation_home, 
            f"prefilter_{self.signature}.json"
        )
        self.gen_qualified_hot_data_file = os.path.join(
            self.generation_home, 
            f"qualified_aug_hot_{self.signature}.csv"
        )
        self.gen_qualified_test_data_file = os.path.join(
            self.generation_home, 
            f"qualified_aug_test_{self.signature}.csv"
        )

        ####################################################

        self.sel_sample_name = os.path.join(
            self.selection_home, 
            f"sel_sample_{self.signature}"
        )
        self.sel_llm_suggestion_name = os.path.join(
            self.selection_home, 
            f"sel_llm_suggestion_{self.signature}"
        )
        self.sel_rf_suggestion_name = os.path.join(
            self.selection_home, 
            f"sel_rf_suggestion_{self.signature}"
        )
        self.sel_eval_model_name = os.path.join(
            self.ml_model_home, 
            self.dataset_name,
            "selection", 
            self.signature
        )
        self.sel_data_hot_aug = os.path.join(
            self.selection_home, 
            f"data_hot_aug_{self.signature}.csv"
        )
        self.sel_data_test_aug = os.path.join(
            self.selection_home, 
            f"data_test_aug_{self.signature}.csv"
        )
        self.sel_lasso_path = os.path.join(
            self.ml_model_home, 
            self.dataset_name,
            "selection/lasso", 
        )

