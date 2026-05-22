#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSERandSample(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_DATA_RAND_SAMPLING"] = True
        super().__init__(config=config)
