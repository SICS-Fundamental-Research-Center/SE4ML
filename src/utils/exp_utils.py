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

    # pre_model, pre_score = enricher.pre_eval()
    # post_model, post_score = enricher.post_eval()
    # enrich_gain = post_score - pre_score

    # print(f"Pre-model: {pre_model}, Pre-score: {pre_score}")
    # print(f"Post-model: {post_model}, Post-score: {post_score}")
    # print(f"Improvement: {enrich_gain}")
