#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoSampleGen(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_ERROR_BASED_SAMPLING_GENERATION"] = False  
        super().__init__(config=config)
