#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoLLM(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_LLM_AGGREGATION"] = False
        config["ENABLE_LLM_SUGGESTION"] = False
        super().__init__(config=config)
