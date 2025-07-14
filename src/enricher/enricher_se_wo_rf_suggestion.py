#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoRFSuggestion(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_RF_SUGGESTION"] = False
        super().__init__(config=config)
