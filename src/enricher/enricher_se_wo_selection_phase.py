#!/usr/bin/env python3

from .enricher_se import EnricherSE

class EnricherSEwoSelectionPhase(EnricherSE):
    
    def __init__(self, config) -> None:
        config["ENABLE_SELECTION_PHASE"] = False  
        super().__init__(config=config)
