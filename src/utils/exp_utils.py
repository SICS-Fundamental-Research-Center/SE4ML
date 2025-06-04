#!/usr/bin/env python3

from enricher import EnricherOpenFE, EnricherSE

def eval_enrich(model: str, config_path: str) -> None:

    model_dict = {
        "openfe": EnricherOpenFE,
        "se": EnricherSE,
    }

    enricher = model_dict[model](config_path=config_path)

    enricher.data_init()
    enricher.enrich()

    _ = enricher.pre_eval(method=model)
    _ = enricher.post_eval(method=model)

    enricher.report()
