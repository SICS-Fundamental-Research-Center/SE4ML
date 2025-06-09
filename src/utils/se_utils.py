#!/usr/bin/env python3

import os
import yaml
from . import se_generation, se_selection, SEParams
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def generation(hot_data: pd.DataFrame, 
               hot_binned_data: pd.DataFrame,
               test_data: pd.DataFrame,
               params: SEParams) -> (list, pd.DataFrame, pd.DataFrame):
    """
    Generate new features and populate the hot and test data with them.

    Input:
        - hot_data: SE4ML-visible data. It contains training and validation parts.
        - test_data: User-visible data. It's only involved in the population phase.
        - params: Runtime parameters.
    Output:
        - qualified_candidates: List of qualified candidate features.
        - qualified_aug_data_hot: Hot data with new features.
        - qualified_aug_data_test: Test data with new features.
    """

    # Load the generated data if it exists.
    if os.path.exists(params.gen_qualified_hot_data_file) and \
         os.path.exists(params.gen_qualified_test_data_file):
        logger.info(
            f"Loading qualified augmented hot data from {params.gen_qualified_hot_data_file}."
        )
        qualified_aug_data_hot = pd.read_csv(params.gen_qualified_hot_data_file)
        logger.info(
            f"Loading qualified augmented test data from {params.gen_qualified_test_data_file}."
        )
        qualified_aug_data_test = pd.read_csv(params.gen_qualified_test_data_file)
        qualified_candidates = \
            list(set(qualified_aug_data_hot.columns.tolist()) - set(hot_data.columns.tolist()))
        return qualified_candidates, qualified_aug_data_hot, qualified_aug_data_test


    base_features, cand_features = params.base_schema, []

    # 1. Data sampling.
    sampled_set, sampled_binned_set = se_generation.sample_data(
        hot_data=hot_binned_data,
        hot_binned_data=hot_binned_data,
        params=params
    )

    # 2. External feature extraction.
    external_feature_list = se_generation.external_feat_extraction(
        sampled_binned_data=sampled_binned_set,
        params=params
    )
    cand_features.extend(external_feature_list)

    # 3. Feature aggregation.
    agg_ops = se_generation.get_aggregation_operators(
        sampled_data=sampled_set, 
        data_schema=base_features + cand_features,
        params=params
    )

    # 4. Data population.
    qualified_aug_data_hot, agg_feats_hot = se_generation.transform(
        df=hot_data, 
        data_schema=base_features + cand_features,
        feature_specs=agg_ops, 
        tag="hot",
        params=params
    )
    qualified_aug_data_test, agg_feats_test = se_generation.transform(
        df=test_data, 
        data_schema=base_features + cand_features,
        feature_specs=agg_ops, 
        tag="test",
        params=params
    )
    assert agg_feats_hot == agg_feats_test, (
        f"The aggregated features for hot and test data do not match: "
        f"{agg_feats_hot} != {agg_feats_test}"
    )
    cand_features.extend(agg_feats_hot)

    # 5. Feature prefiltering.
    qualified_candidates = se_generation.perfilter(
        df=qualified_aug_data_hot,
        base_features=base_features,
        cand_features=cand_features,
        params=params
    )
    qualified_aug_data_hot.drop(
        columns=list(set(cand_features) - set(qualified_candidates)), inplace=True
    )
    qualified_aug_data_hot.reset_index(drop=True, inplace=True)
    qualified_aug_data_hot.to_csv(
        params.gen_qualified_hot_data_file, index=False
    )
    logger.info(
        f"Saved qualified augmented hot data to {params.gen_qualified_hot_data_file}."
    )
    qualified_aug_data_test.drop(
        columns=list(set(cand_features) - set(qualified_candidates)), inplace=True
    )
    qualified_aug_data_test.reset_index(drop=True, inplace=True)
    qualified_aug_data_test.to_csv(
        params.gen_qualified_test_data_file, index=False
    )
    logger.info(
        f"Saved qualified augmented test data to {params.gen_qualified_test_data_file}."
    )

    return qualified_candidates, qualified_aug_data_hot, qualified_aug_data_test


def selection(qualified_aug_data_hot: pd.DataFrame, 
              qualified_aug_data_test: pd.DataFrame,
              base_feats: list,
              selection_pool: list,
              params: SEParams) -> (pd.DataFrame, pd.DataFrame):
    
    """
    Select features from the qualified candidates.
    
    Input:
        - hot_data: SE4ML-visible data. It contains training and validation parts.
        - test_data: User-visible data. It's only involved in the population phase.
        - selection_pool: List of qualified candidate features.
        - params: Runtime parameters.
    Output:
        - data_hot_aug: Hot data with selected features.
        - data_test_aug: Test data with selected features.
    """

    # Load the data with selected features if it exists.
    if os.path.exists(params.sel_data_hot_aug) and \
         os.path.exists(params.sel_data_test_aug):
        logger.info(
            f"Loading selected features from {params.sel_data_hot_aug}."
        )
        data_hot_aug = pd.read_csv(params.sel_data_hot_aug)
        logger.info(
            f"Loading selected features from {params.sel_data_test_aug}."
        )
        data_test_aug = pd.read_csv(params.sel_data_test_aug)
        return data_hot_aug, data_test_aug


    # Integrity checks.
    assert len(selection_pool) >= params.selection_budget, (
        f"The number of qualified candidates {len(selection_pool)} "
        f"is less than the selection budget {params.selection_budget}."
    )

    selected_feats = []
    loss_table = None
    iter_num, prev_acc = 0, 0

    while len(selected_feats) < params.selection_budget:
        # 1. Sample data.
        sampled_set = se_selection.sample_data(
            hot_data=qualified_aug_data_hot,
            loss_table=loss_table,
            iter_num=iter_num,
            params=params
        )

        # 2. Feature suggestion.
        suggested_feats = se_selection.feature_suggestion(
            iter_num=iter_num,
            data_sample=sampled_set,
            candidate_feats=selection_pool,
            params=params
        )

        # 3. Monolithic selection.
        selected_feature, acc, loss_series = se_selection.feature_selection(
            iter_num=iter_num,
            prev_acc=prev_acc,
            qualified_aug_data=qualified_aug_data_hot,
            current_view=base_feats+selected_feats,
            suggested_candidates=suggested_feats,
            params=params
        )

        # 4. Update the loss table.
        if loss_table is None:
            loss_table = pd.DataFrame({
                "avg": 0.0,
                "loss": loss_series,
            })
        else:
            loss_table["avg"] = \
                (loss_table["avg"] * iter_num + loss_series) / (iter_num + 1)
            loss_table["loss"] = loss_series
        
        # 5. Update the selected features.
        selected_feats.append(selected_feature)
        selection_pool.remove(selected_feature)
        logger.info(f"Iteration {iter_num}: Selected feature: {selected_feature}, Accuracy: {acc}")
        logger.info(f"Iteration {iter_num}: Selection pool: {selection_pool}")

        iter_num += 1
    
    # Project the selected features onto the hot and test data.
    data_hot_aug = qualified_aug_data_hot[base_feats + selected_feats]
    data_test_aug = qualified_aug_data_test[base_feats + selected_feats]

    # Save the selected features
    data_hot_aug.to_csv(
        params.sel_data_hot_aug, index=False
    )
    logger.info(
        f"Saved selected features to hot data augmentation file: {params.sel_data_hot_aug}"
    )
    data_test_aug.to_csv(
        params.sel_data_test_aug, index=False
    )
    logger.info(
        f"Saved selected features to test data augmentation file: {params.sel_data_test_aug}"
    )
    return data_hot_aug, data_test_aug
