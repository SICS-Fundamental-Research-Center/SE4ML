#!/usr/bin/env python3

import yaml
from .enricher_base import EnricherBase
from utils import se_utils

class EnricherSE(EnricherBase):
    
    def __init__(self, config_path: str) -> None:
        super().__init__(config_path=config_path)

        """ Parameters """
        self.config_path = config_path
        with open(self.config_path, "r") as config_file:
            self.config = yaml.safe_load(config_file)
        self.sampling_temperature = self.config.get("SAMPLING_TEMPERATURE")


    def enrich(self) -> None:
        self.feature_generation()

    def feature_generation(self) -> None:
        # Biased sampling.
        sampled_set = se_utils.get_representative_data(
            self.data_hot, self.data_hot, 
            self.eval_metric, self.target,
            self.sampling_temperature,
            self.random_seed)

        # TODO: External feature extraction.

        # Feature aggregation.

        # Feature prefiltering.

    def feature_selection(self) -> None:
        pass

    def data_population(self) -> None:
        pass

    
