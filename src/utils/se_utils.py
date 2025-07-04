#!/usr/bin/env python3

import os
import yaml
from . import se_generation, se_selection, SEParams
import pandas as pd
import numpy as np
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from autogluon.tabular import TabularPredictor
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def generation(hot_data: pd.DataFrame, 
            #    hot_binned_data: pd.DataFrame,
               test_data: pd.DataFrame,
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
    sampled_set = se_generation.sample_data(
        hot_data=hot_data,
        params=params
    )

    # 2. External feature extraction.
    external_feature_list = se_generation.external_feat_extraction(
        sampled_data=sampled_set,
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



def selection_lasso(qualified_aug_data_hot: pd.DataFrame,
                    qualified_aug_data_test: pd.DataFrame,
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

    selected_feats = []
    loss_table = None
    iter_num, prev_acc = 0, 0


    for i in range(params.selection_budget):
        """ Using LASSO-i. """
        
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




    selection_budget = params.selection_budget

    training_data = qualified_aug_data_hot.copy().dropna()
    
    X, y = training_data.drop(columns=[params.target]), training_data[params.target]
    
    # Assuming X is a DataFrame
    categorical_columns = X.select_dtypes(include=['object', 'category']).columns

    # Apply OneHotEncoder to categorical columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), categorical_columns)
        ],
        remainder='passthrough'  # Leave other columns unchanged
    )

    # Transform X
    X_transformed = preprocessor.fit_transform(X)

    # Transform X, y into numpy arrays
    y = y.to_numpy()

    clf = LogisticRegression(
        random_state=42,
        penalty='l1',
        solver='saga',
        C=1.0,
        max_iter=1024,
    ).fit(X_transformed, y)

    logger.info(X.shape)
    logger.info(X_transformed.shape)

    logger.info(clf.coef_.shape)

    coefs = clf.coef_[0]  # For multiclass, this will be a 2D array
    coef_df = pd.DataFrame({
        'feature': X.columns,
        'coefficient': coefs
    })

    coef_ordered_df = \
        coef_df.sort_values(by='coefficient', key=abs, ascending=False)


    print(coef_ordered_df)
    print(selection_pool)
    print(coef_ordered_df['feature'].tolist())

    num_selected = 0
    selected_features = []
    for f in coef_ordered_df['feature'].tolist():
        if f in selection_pool:
            selected_features.append(f)
            num_selected += 1
            if num_selected >= selection_budget:
                break
    logger.info(f"Selected features: {selected_features}")

    aug_schema = base_feats + selected_features

    return qualified_aug_data_hot[aug_schema], qualified_aug_data_test[aug_schema]

    # hyperparameters = {
    #     'LR': {
    #         'penalty': 'l1',
    #         'solver': 'saga',
    #         'C': 1.0,
    #         'max_iter': 1000,
    #     }
    # }



    # if os.path.exists(params.sel_lasso_path):
    #     logger.info(f"Loading Lasso predictor from {params.sel_lasso_path}.")
    #     lasso_predictor = TabularPredictor.load(params.sel_lasso_path)
    # else:
    #     lasso_predictor = TabularPredictor(
    #         label=params.target,
    #         path=params.sel_lasso_path
    #     ).fit(
    #         train_data=qualified_aug_data_hot,
    #         hyperparameters=hyperparameters,
    #         verbosity=0
    #     )
    # lasso_predictor = TabularPredictor(
    #     label=params.target,
    #     path=params.sel_lasso_path
    # ).fit(
    #     train_data=qualified_aug_data_hot,
    #     hyperparameters=hyperparameters,
    #     verbosity=0
    # )

    # lasso_model = lasso_predictor._trainer.load_model('LinearModel')  
    # features = lasso_model.features  # Feature names used by the model
    # coefs_matrix = lasso_model.model.coef_
    # class_labels = lasso_predictor.class_labels

    # print(features, len(features))
    # print(qualified_aug_data_hot.columns.tolist(), len(qualified_aug_data_hot.columns.tolist()))
    # print(qualified_aug_data_hot.shape)
    # print(coefs_matrix.shape)
    # print(coefs_matrix)
    # print(class_labels)

    # all_coef_dfs = []
    # for i, class_label in enumerate(class_labels):
    #     class_coefs = coefs_matrix[i]
    #     coef_df = pd.DataFrame({
    #         'feature': features,
    #         'coefficient': class_coefs,
    #         'class': class_label
    #     })
    #     all_coef_dfs.append(coef_df)
    # full_coef_df = pd.concat(all_coef_dfs)

    # all_selected_sorted = all_selected.sort_values(
    #     by='coefficient', key=abs, ascending=False)
    # print(all_selected_sorted)




    # return None, None



def selection(qualified_aug_data_hot: pd.DataFrame, 
              qualified_aug_data_test: pd.DataFrame,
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
        data_hot_aug = pd.read_csv(params.sel_data_hot_aug)
        logger.info(
            f"Loading selected features from {params.sel_data_test_aug}."
        )
        data_test_aug = pd.read_csv(params.sel_data_test_aug)
        return data_hot_aug, data_test_aug


    if len(selection_pool)  < params.selection_budget:
         # Project the selected features onto the hot and test data.
        data_hot_aug = qualified_aug_data_hot[base_feats + selection_pool]
        data_test_aug = qualified_aug_data_test[base_feats + selection_pool]

        if not os.path.exists(params.selection_home):
            os.makedirs(params.selection_home)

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


    selected_feats, accs = [[]], []
    best_feats, best_acc = [], 0
    loss_table = None
    iter_num = 0

    for iter_num in range(params.selection_budget):
        # 1. Cross-validation.
        acc, loss_series = se_selection.cross_validation(
            iter_num=iter_num,
            qualified_aug_data=qualified_aug_data_hot,
            data_schema=base_feats + selected_feats[-1],
            params=params
        )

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
        sampled_set = se_selection.sample_data(
            hot_data=qualified_aug_data_hot,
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
        sels = se_selection.lasso_selection(
            iter_num=iter_num,
            qualified_aug_data=qualified_aug_data_hot,
            base_schema=base_feats,
            suggested_candidates=suggested_feats,
            params=params
        )
        selected_feats.append(sels)


    acc, _ = se_selection.cross_validation(
        iter_num = params.selection_budget,
        qualified_aug_data=qualified_aug_data_hot,
        data_schema=base_feats + selected_feats[-1],
        params=params
    )
    accs.append(acc)
    if acc > best_acc:
        best_acc = acc
        best_feats = selected_feats[-1]
        logger.info(
            f"New best accuracy {best_acc} with features: {best_feats}"
        )

        
    # Project the selected features onto the hot and test data.
    data_hot_aug = qualified_aug_data_hot[base_feats + best_feats]
    data_test_aug = qualified_aug_data_test[base_feats + best_feats]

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
