#!/usr/bin/env python3

import os
import json
from . import se_generation, SEParams, se_selection, common
import pandas as pd
import logging
import warnings

from openfe import OpenFE
from openfe import transform as ofe_transform
from .openfe_utils import get_openfe_operators_string

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)



def generation(data_hot: pd.DataFrame, 
               data_test: pd.DataFrame,
               encoded_base_data_hot: pd.DataFrame,
               params: SEParams) -> tuple[list, pd.DataFrame, pd.DataFrame]:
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
        aug_data_hot = pd.read_csv(params.gen_qualified_hot_data_file)
        logger.info(
            f"Loading qualified augmented test data from {params.gen_qualified_test_data_file}."
        )
        aug_data_test = pd.read_csv(params.gen_qualified_test_data_file)
        qualified_candidates = \
            list(set(aug_data_hot.columns.tolist()) - set(data_hot.columns.tolist()))
        return qualified_candidates, aug_data_hot, aug_data_test


    base_schema, cand_features = params.base_schema, []

    # 1. Data sampling.
    # The returned sampled_set contains base + external features.
    sampled_set, encoded_sampled_set, encoded_sampled_full_set = se_generation.sample_data(
        encoded_base_data_hot=encoded_base_data_hot,
        data_hot=data_hot,
        params=params
    )

    assert params.enable_aggregation or params.enable_extraction, \
        "At least one of feature extraction or aggregation should be enabled."

    # 2. External feature extraction.
    if params.enable_extraction:
        external_feature_list = se_generation.external_feat_extraction(
            sampled_data=encoded_sampled_full_set,
            params=params
        )
        cand_features.extend(external_feature_list)
        aug_data_hot = data_hot.copy()[base_schema+cand_features]
        aug_data_test = data_test.copy()[base_schema+cand_features]

    if params.enable_aggregation:

        # # 1. Run openfe to generate aggregated features and their operators string.
        # aug_data_hot[cand_features] = common.fillna(aug_data_hot[cand_features])
        # aug_data_test[cand_features] = common.fillna(aug_data_test[cand_features])
        # aug_data_hot = common.sanitize_columns(aug_data_hot)
        # aug_data_test = common.sanitize_columns(aug_data_test)

        # ofe = OpenFE()
        # ofe.fit(data=aug_data_hot.drop(columns=[params.target]), label=aug_data_hot[params.target])
        # ori_feats = aug_data_hot.columns
        # aug_data_hot, aug_data_test = ofe_transform(
        #     aug_data_hot, aug_data_test, 
        #     ofe.new_features_list[:params.selection_budget],
        #     n_jobs=1
        # )
        # openfe_new_feats = aug_data_hot.columns[-len(aug_data_hot.columns)+len(ori_feats):]
        # aug_data_hot[openfe_new_feats] = common.fillna(aug_data_hot[openfe_new_feats])
        # aug_data_test[openfe_new_feats] = common.fillna(aug_data_test[openfe_new_feats])
        # openfe_features_hot_df = aug_data_hot[openfe_new_feats]
        # openfe_features_test_df = aug_data_test[openfe_new_feats]
        # operator_string = get_openfe_operators_string(ofe.new_features_list[:params.selection_budget])

        # 2. Run LLM to generate aggregated features and their operators string.
        agg_ops = None
        if params.enable_llm_aggregation and params.enable_generation_phase:
            if params.enable_expert_aggregation:
                # Load the expert aggregation operators.
                agg_ops_path = os.path.join(params.data_home, "agg_operations.json")
                assert os.path.exists(agg_ops_path), \
                    "Expert aggregation operators not found."
                logger.info("Loading expert aggregation operators.")
                with open(agg_ops_path, "r") as f:
                    agg_ops = json.load(f)
            else:
                # 3. Feature aggregation.
                agg_ops = se_generation.get_aggregation_operators(
                    sampled_data=sampled_set[:params.max_llm_sample], 
                    data_schema=base_schema + cand_features,
                    params=params,
                    # examples=operator_string
                )
        # Use pre-defined operators to produce aggregated features without LLM.
        agg_ops = se_generation.enumerate_and_rank_aggregation_operators(
            encoded_sampled_full_data=encoded_sampled_full_set,
            base_schema=base_schema,
            cand_features=cand_features,
            cand_feature_budget=5,
            params=params,
            estimation_model="logistic_regression",
            # estimation_model="xgboost",
            llm_provided_ops=agg_ops
        )

        # 4. Data population.
        assert agg_ops is not None
        all_df = pd.concat([data_hot, data_test], axis=0, ignore_index=True)
        aug_data_all, new_agg_features = se_generation.transform(
            df=all_df, 
            data_schema=base_schema + cand_features,
            feature_specs=agg_ops,
            tag="all",
            params=params
        )
        aug_data_hot = aug_data_all.iloc[:len(data_hot)].reset_index(drop=True)
        aug_data_test = aug_data_all.iloc[len(data_hot):].reset_index(drop=True)
        cand_features.extend(new_agg_features)

        # # Concatenate openfe features and new aggregated features.
        # aug_data_hot = pd.concat([aug_data_hot, openfe_features_hot_df], axis=1)
        # aug_data_test = pd.concat([aug_data_test, openfe_features_test_df], axis=1)
        # cand_features.extend(openfe_new_feats)


    all_aug_df = pd.concat([aug_data_hot, aug_data_test], axis=0, ignore_index=True)
    encoded_aug_data_all = common.binning(all_aug_df, params)
    encoded_aug_data_all = common.encode_categorical(encoded_aug_data_all)
    encoded_aug_data_hot = encoded_aug_data_all.iloc[:len(aug_data_hot)].reset_index(drop=True)
    encoded_aug_data_test = encoded_aug_data_all.iloc[len(aug_data_hot):].reset_index(drop=True)

    # 5. Feature prefiltering.
    base_features = base_schema.copy()
    for k in params.pk:
        if k in base_schema:
            base_features.remove(k)
    if params.enable_generation_phase:
        qualified_candidates = se_generation.perfilter(
            df=encoded_aug_data_hot,
            base_features=base_features,
            cand_features=cand_features,
            params=params
        )
    else:
        qualified_candidates = cand_features
    logger.critical(
        f"Qualified candidates after prefiltering: {qualified_candidates}"
    )
    encoded_aug_data_hot.drop(
        columns=list(set(cand_features) - set(qualified_candidates)), inplace=True
    )
    encoded_aug_data_hot.reset_index(drop=True, inplace=True)
    encoded_aug_data_hot.to_csv(
        params.gen_qualified_hot_data_file, index=False
    )
    logger.info(
        f"Saved qualified augmented hot data to {params.gen_qualified_hot_data_file}."
    )
    encoded_aug_data_test.drop(
        columns=list(set(cand_features) - set(qualified_candidates)), inplace=True
    )
    encoded_aug_data_test.reset_index(drop=True, inplace=True)
    encoded_aug_data_test.to_csv(
        params.gen_qualified_test_data_file, index=False
    )
    logger.info(
        f"Saved qualified augmented test data to {params.gen_qualified_test_data_file}."
    )

    return qualified_candidates, encoded_aug_data_hot, encoded_aug_data_test


def selection(encoded_aug_data_hot: pd.DataFrame, 
              encoded_aug_data_test: pd.DataFrame,
              base_feats: list,
              selection_pool: list,
              params: SEParams) -> tuple[pd.DataFrame, pd.DataFrame]:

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
        encoded_data_hot_aug = pd.read_csv(params.sel_data_hot_aug)
        logger.info(
            f"Loading selected features from {params.sel_data_test_aug}."
        )
        encoded_data_test_aug = pd.read_csv(params.sel_data_test_aug)
        return encoded_data_hot_aug, encoded_data_test_aug


    if not params.enable_selection_phase:
        selection_pool = selection_pool[:params.selection_budget]

    assert params.selection_budget
    if (len(selection_pool) < params.selection_budget) or (not params.enable_selection_phase):
         # Project the selected features onto the hot and test data.
        encoded_data_hot_aug = encoded_aug_data_hot[base_feats + selection_pool]
        encoded_data_test_aug = encoded_aug_data_test[base_feats + selection_pool]

        if not os.path.exists(params.selection_home):
            os.makedirs(params.selection_home)

        # Save the selected features
        encoded_data_hot_aug.to_csv(
            params.sel_data_hot_aug, index=False
        )
        logger.info(
            f"Saved selected features to hot data augmentation file: {params.sel_data_hot_aug}"
        )
        encoded_data_test_aug.to_csv(
            params.sel_data_test_aug, index=False
        )
        logger.info(
            f"Saved selected features to test data augmentation file: {params.sel_data_test_aug}"
        )
        return encoded_data_hot_aug, encoded_data_test_aug

    selected_dual_feats = [[[]], [[]]]
    selected_feats, accs = [], []
    best_feats, best_acc = [], 0
    loss_table = None
    iter_num = 0

    for iter_num in range(params.selection_budget):
        # 1. Cross-validation.
        acc_lasso, loss_series_lasso = se_selection.cross_validation(
            iter_num=iter_num,
            qualified_aug_data=encoded_aug_data_hot,
            data_schema=base_feats + selected_dual_feats[0][-1],
            params=params,
            tag="lasso",
        )
        acc_residual, loss_series_residual = se_selection.cross_validation(
            iter_num=iter_num,
            qualified_aug_data=encoded_aug_data_hot,
            data_schema=base_feats + selected_dual_feats[1][-1],
            params=params,
            tag="residual",
        )
        acc, loss_series = None, None
        if acc_lasso > acc_residual:
            acc, loss_series = acc_lasso, loss_series_lasso
            selected_feats.append(selected_dual_feats[0][-1])
            logger.info("Adopting lasso selection results.")
        else:
            acc, loss_series = acc_residual, loss_series_residual
            selected_feats.append(selected_dual_feats[1][-1])
            logger.info("Adopting residual selection results.")

        # Update acc and loss table.
        accs.append(acc)
        if loss_table is None:
            loss_table = pd.DataFrame({
                "avg": loss_series,
                "loss": loss_series,
            })
        else:
            loss_table["avg"] = \
                (loss_table["avg"] * iter_num + loss_series) / (iter_num + 1)
            loss_table["loss"] = loss_series
        # Update the best accuracy and features.
        if acc > best_acc:
            best_acc = acc
            best_feats = selected_feats[-1]
            logger.info(
                f"New best accuracy {best_acc} with features: {best_feats}"
            )

        # 2. Data sampling.
        sampled_set = None
        if not params.enable_data_sampling:
            sampled_set = encoded_aug_data_hot
        elif not params.enable_error_based_sampling_selection or params.enable_data_rand_sampling:
            sampled_set = se_selection.sample_data(
                hot_data=encoded_aug_data_hot,
                loss_table=None,
                iter_num=iter_num,
                params=params
            )
        else:
            sampled_set = se_selection.sample_data(
                hot_data=encoded_aug_data_hot,
                loss_table=loss_table,
                iter_num=iter_num,
                params=params
            )


        # 3. Feature suggestion.
        suggested_feats = se_selection.feature_suggestion(
            iter_num=iter_num,
            accs=accs,
            atts=selected_feats,
            data_sample=sampled_set,
            candidate_feats=selection_pool,
            params=params
        )

        # 4. Selection.
        sels_lasso = se_selection.lasso_selection(
            iter_num=iter_num,
            qualified_aug_data=encoded_aug_data_hot,
            base_schema=base_feats,
            suggested_candidates=suggested_feats,
            params=params
        )

        sels_residual = se_selection.residual_selection(
            qualified_aug_data=encoded_aug_data_hot,
            base_schema=base_feats,
            prev_selected_features=selected_feats[-1],
            suggested_candidates=suggested_feats,
            params=params
        )

        selected_dual_feats[0].append(sels_lasso)
        selected_dual_feats[1].append(sels_residual)


    acc_lasso, _ = se_selection.cross_validation(
        iter_num = params.selection_budget,
        qualified_aug_data=encoded_aug_data_hot,
        data_schema=base_feats + selected_dual_feats[0][-1],
        params=params,
        tag="lasso"
    )
    acc_residual, _ = se_selection.cross_validation(
        iter_num = params.selection_budget,
        qualified_aug_data=encoded_aug_data_hot,
        data_schema=base_feats + selected_dual_feats[1][-1],
        params=params,
        tag="residual"
    )

    if acc_lasso > acc_residual:
        acc = acc_lasso
        selected_feats.append(selected_dual_feats[0][-1])
        logger.info("Adopting lasso selection results.")
    else:
        acc = acc_residual
        selected_feats.append(selected_dual_feats[1][-1])
        logger.info("Adopting residual selection results.")
    accs.append(acc)
    if acc > best_acc:
        best_acc = acc
        best_feats = selected_feats[-1]
        logger.info(
            f"New best accuracy {best_acc} with features: {best_feats}"
        )

        
    # Project the selected features onto the hot and test data.
    encoded_data_hot_aug = encoded_aug_data_hot[base_feats + best_feats]
    encoded_data_test_aug = encoded_aug_data_test[base_feats + best_feats]

    # Save the selected features
    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    encoded_data_hot_aug.to_csv(
        params.sel_data_hot_aug, index=False
    )
    logger.info(
        f"Saved selected features to hot data augmentation file: {params.sel_data_hot_aug}"
    )
    encoded_data_test_aug.to_csv(
        params.sel_data_test_aug, index=False
    )
    logger.info(
        f"Saved selected features to test data augmentation file: {params.sel_data_test_aug}"
    )
    return encoded_data_hot_aug, encoded_data_test_aug
