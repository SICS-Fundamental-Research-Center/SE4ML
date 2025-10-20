#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwExpertAggregation(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_EXPERT_AGGREGATION"] = True
        super().__init__(config=config)
