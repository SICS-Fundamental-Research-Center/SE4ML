#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoAggregation(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_AGGREGATION"] = False
        super().__init__(config=config)
