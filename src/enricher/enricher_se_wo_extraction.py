#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoExtraction(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_EXTRACTION"] = False  
        super().__init__(config=config)
