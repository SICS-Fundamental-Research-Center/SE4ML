#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoSample(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_DATA_SAMPLING"] = False
        super().__init__(config=config)
