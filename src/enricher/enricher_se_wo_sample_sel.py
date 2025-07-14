#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoSampleSel(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_ERROR_BASED_SAMPLING_SELECTION"] = False
        super().__init__(config=config)
