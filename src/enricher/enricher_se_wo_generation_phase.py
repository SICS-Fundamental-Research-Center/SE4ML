#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoGenerationPhase(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_GENERATION_PHASE"] = False  
        super().__init__(config=config)
