#!/usr/bin/env python3

from .enricher_base import EnricherBase

class EnricherSE(EnricherBase):
    
    def __init__(self, config_path: str) -> None:
        super().__init__(config_path=config_path)

        """ Parameters """

    def enrich(self) -> None:
        pass

    def feature_generation(self) -> None:
        pass

    def feature_selection(self) -> None:
        pass

    def data_population(self) -> None:
        pass

    
