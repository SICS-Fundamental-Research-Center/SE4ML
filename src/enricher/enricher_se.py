#!/usr/bin/env python3

import os
import pandas as pd
import yaml
import json
import logging
from .enricher_base import EnricherBase
from utils import se_utils, SEParams

logger = logging.getLogger(__name__)

class EnricherSE(EnricherBase):
    
    def __init__(self, config_path: str) -> None:
        super().__init__(config_path=config_path)

        """ Parameters """
        self.se_params = SEParams(config_path=config_path)

        # Generation phase
        self.qualified_candidates = []
        self.qualified_aug_data_hot = None
        self.qualified_aug_data_test = None

        # Selection phase
        self.loss_table = None


    def enrich(self) -> None:
        self.qualified_candidates, self.qualified_aug_data_hot, \
            self.qualified_aug_data_test = se_utils.generation(
                hot_data=self.data_hot,
                test_data=self.data_test,
                params=self.se_params
            )

        self.data_hot_aug, self.data_test_aug = se_utils.selection(
            qualified_aug_data_hot=self.qualified_aug_data_hot,
            qualified_aug_data_test=self.qualified_aug_data_test,
            base_feats=self.data_hot.columns.tolist(),
            selection_pool=self.qualified_candidates,
            params=self.se_params,
        )

        # self.feature_generation()
        # self.feature_selection()


    def feature_generation(self) -> None:

        base_features = self.data_hot.columns.tolist()
        cand_features = []

        # Biased sampling.
        sampled_set = se_utils.sample_data_gen(
            hot_data=self.data_hot,
            params=self.se_params
        )

        # TODO: External feature extraction.

        # Feature aggregation.
        agg_ops = se_utils.get_aggregation_operators(
            sampled_data=sampled_set,
            params=self.se_params
        )

        # Transform the data.
        (self.qualified_aug_data_hot, agg_feats_hot) = se_utils.transform(
            df=self.data_hot, 
            feature_specs=agg_ops, 
            params=self.se_params, 
            tag="hot"
        )
        (self.qualified_aug_data_test, agg_feats_test) = se_utils.transform(
            df=self.data_test, 
            feature_specs=agg_ops, 
            params=self.se_params,
            tag="test"
        )
        
        assert agg_feats_hot == agg_feats_test, f"The aggregated features for hot and test data do not match: {agg_feats_hot} != {agg_feats_test}"
        cand_features.extend(agg_feats_hot)

        # Feature prefiltering.
        qualified_candidates = se_utils.perfilter(
            df=self.qualified_aug_data_hot,
            base_features=base_features,
            cand_features=cand_features,
            params=self.se_params,
        )
        self.qualified_aug_data_hot.drop(
            columns=list(set(cand_features) - set(qualified_candidates)), inplace=True)
        self.qualified_aug_data_test.drop(
            columns=list(set(cand_features) - set(qualified_candidates)), inplace=True)
        self.qualified_candidates = qualified_candidates
        # Reset index of the qualified augmented data.
        self.qualified_aug_data_hot.reset_index(drop=True, inplace=True)
        self.qualified_aug_data_test.reset_index(drop=True, inplace=True)

        if not os.path.exists(self.se_params.generation_home):
            os.makedirs(self.se_params.generation_home)
        self.qualified_aug_data_hot.to_csv(
           self.se_params.gen_qualified_hot_data_file, index=False
        )
        logger.info(f"Saved qualified augmented data to {self.se_params.gen_qualified_hot_data_file}.")
        self.qualified_aug_data_test.to_csv(
            self.se_params.gen_qualified_test_data_file, index=False
        )
        logger.info(f"Saved qualified augmented data to {self.se_params.gen_qualified_test_data_file}.")
        

    def feature_selection(self) -> None:

        # For testing, we can skip the generation phase once we have saved the intermediate data.
        if self.qualified_aug_data_hot is None or len(self.qualified_candidates) == 0:
            logger.warning("No qualified candidates found. Try to load it from the disk.")
            self.qualified_aug_data_hot = pd.read_csv(
                self.se_params.gen_qualified_hot_data_file
            )
            self.qualified_aug_data_test = pd.read_csv(
                self.se_params.gen_qualified_test_data_file
            )
            self.qualified_candidates = list(
                set(self.qualified_aug_data_hot.columns.tolist()) - \
                    set(self.data_hot.columns.tolist())
            )

        assert len(self.qualified_candidates) > self.selection_budget, (
            f"The number of qualified candidates {len(self.qualified_candidates)} "
            f"is less than the selection budget {self.selection_budget}."
        )

        base_feats, selected_feats, selection_pool = \
            self.data_hot.columns.tolist(), [], self.qualified_candidates
        iter_num, prev_acc = 0, 0

        # Iteratively select features until the selection budget is met.
        while len(selected_feats) < self.se_params.selection_budget:

            sampled_set = se_utils.sample_data_sel(
                hot_data=self.qualified_aug_data_hot,
                loss_table=self.loss_table,
                iter_num=iter_num,
                params=self.se_params)

            # Feature suggestion.
            suggested_feats = se_utils.feature_suggestion(
                iter_num=iter_num,
                data_sample=sampled_set,
                candidate_feats=self.qualified_candidates,
                params=self.se_params
            )

            logger.info(
                f"Iteration {iter_num}: Suggested features: {suggested_feats}"
            )

            # Monolithic selection.
            (selected_feature, acc, loss_series) = se_utils.feature_selection(
                iter_num=iter_num,
                prev_acc=prev_acc,
                qualified_aug_data=self.qualified_aug_data_hot,
                current_view=base_feats+selected_feats,
                suggested_candidates=suggested_feats,
                params=self.se_params
            )

            # Update the loss table.
            if self.loss_table is None:
                self.loss_table = pd.DataFrame({
                    "loss": loss_series,
                    "avg": 0.0,
                })
            else:
                self.loss_table["avg"] = (self.loss_table["avg"] * iter_num + loss_series) / (iter_num + 1)
                self.loss_table["loss"] = loss_series

            # Update the selected features and the selection pool.
            selected_feats.append(selected_feature)
            selection_pool.remove(selected_feature)
            logger.info(f"Iteration {iter_num}: Selected feature: {selected_feature}")
            logger.info(f"Iteration {iter_num}: Selection pool: {selection_pool}")

            iter_num += 1


        # Project the selected features onto the qualified augmented data.
        self.data_hot_aug = self.qualified_aug_data_hot[base_feats + selected_feats]
        self.data_test_aug = self.qualified_aug_data_test[base_feats + selected_feats]

        # Save the selected features
        self.data_hot_aug.to_csv(
            self.se_params.sel_data_hot_aug, index=False
        )
        self.data_test_aug.to_csv(
            self.se_params.sel_data_test_aug, index=False
        )
        logger.info(f"Saved augmented data.")
    
