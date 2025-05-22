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


    def enrich(self) -> None:
        self.feature_generation()

    def feature_generation(self) -> None:
        generation_tmp_home = os.path.join(self.data_home, "generation")
        ml_model_home = os.path.join(self.PROJECT_ROOT, "src/AutogluonModels")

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
        aggregated_data = se_utils.transform(
            df=self.data_hot, feature_specs=agg_ops, generation_tmp_home=generation_tmp_home)


        # with open(os.path.join(self.data_home, "sampled_set.csv"), "r", encoding="utf-8") as f:
        #     data_samples = f.read()
        # with open(os.path.join(self.data_home, "meta.json"), "r", encoding="utf-8") as f:
        #     metadata = f.read()
        
        # agg_columns = self.data_hot.columns.tolist().remove(self.target)

        # agg_prompt = prompts.PROMPTS["FEAT_AGG"].format(
        #     metadata=metadata,
        #     data_samples=data_samples,
        #     target=self.target,
        #     min_length=self.aggregation_lower_bar,
        #     domain=str(agg_columns),
        # )
        # resp = common.chat(agg_prompt, self.model, self.api_key, self.model_base_url)
        # with open(os.path.join(self.data_home, "agg_operators.json"), "w", encoding="utf-8") as f:
        #     f.write(resp.choices[0].message.content)
        
        # with open(os.path.join(self.data_home, "agg_operators.json"), "r", encoding="utf-8") as f:
        #     agg_operators = json.load(f)
        
        # aggregated_data = se_utils.apply_feature_lambdas(df=self.data_hot, feature_specs=agg_operators)
        # aggregated_data.to_csv(os.path.join(self.data_home, "agg_data.csv"), index=False)

        # TODO: Feature prefiltering.

    def feature_selection(self) -> None:
        pass

    def data_population(self) -> None:
        pass

    
