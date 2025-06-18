#!/usr/bin/env python3

import os
import json
import yaml
import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_selection import mutual_info_regression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_selector as selector
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import KFold
from . import prompts, common, SEParams
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def sample_data(hot_data: pd.DataFrame, 
                loss_table: pd.DataFrame,
                iter_num: int,
                params: SEParams) -> pd.DataFrame:
    """
    The loss_table is either None or a DataFrame with 
      the loss of each tuple in each evaluation round.

    The loss_table contains two columns:
      - loss: the current round loss.
      - avg: the average loss across all previous rounds.
    """

    sampled_data_path = f"{params.sel_sample_name}_{iter_num}.csv"
    
    # Accept-reject sampling.
    np.random.seed(params.random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    loss = None

    if loss_table is None:
        logger.info(
            "Employ uniform sampling since the loss table is"
            "not yet initialized.")
        loss = np.full(len(hot_data), 1 / len(hot_data))
    else:
        """
        p(t) := (exp(l_i(t) + AVG(l(t)))) /
                sum_{t' in D} exp(l_i(t') + AVG(l(t')))
        """
        # Compute softmax loss.
        # TODO: Discss whether to include a temperature parameter.
        loss_table['score'] = np.exp(loss_table['loss'] + loss_table['avg'])
        sum_score = loss_table['score'].sum()
        loss = loss_table['score'] / sum_score

    accept_vec = random_indicators < loss

    # Data sampling.
    sampled_data = hot_data[accept_vec]
    # Clip the sampled data to fit the max sample size.
    if len(sampled_data) > params.max_sample_size:
        sampled_data = sampled_data.sample(n=params.max_sample_size, random_state=params.random_seed)

    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    sampled_data.to_csv(sampled_data_path, index=False)
    logger.info(f"Saved sampled data to {sampled_data_path}")

    if len(sampled_data) == 0:
        logger.warning("Sampled data is empty. Please check the loss table or the sampling parameters.")
        logger.info(loss_table)
        logger.info(random_indicators)
        while True:
            pass
    return sampled_data


def suggest_by_random_forest(iter_num: int,
                             data_sample: pd.DataFrame,
                             candidate_feats: list,
                             params: SEParams) -> list:
    # Load the RF cache if it exists.
    rf_suggestion_file = f"{params.sel_rf_suggestion_name}_{iter_num}.json"
    if os.path.exists(rf_suggestion_file):
        logger.info("Loading RF suggested features from cache.")
        with open(rf_suggestion_file, "r") as f:
            return json.load(f)[:params.rf_suggestion_budget]

    assert params.target in data_sample.columns, f"Target {params.target} not in data columns."
    assert len(candidate_feats) >= params.rf_suggestion_budget, \
        f"Number of candidate features {len(candidate_feats)} should be greater than random forest budget {params.rf_suggestion_budget}."
    for feat in candidate_feats:
        assert feat in data_sample.columns, f"Candidate feature {feat} not in data columns."
    
    # Construct the data and label.
    X = data_sample.copy().drop(columns=[params.target])
    y = pd.Series(data_sample[params.target])

    # Split the dataset.
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=params.random_seed)

    # Define column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), selector(dtype_exclude="object")),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), selector(dtype_include="object")),
        ]
    )
    
    # Create a pipeline
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("clf", RandomForestClassifier(random_state=params.random_seed))
    ])
    
    # Fit the model
    pipeline.fit(X_train, y_train)

    feature_names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["clf"].feature_importances_
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)

    # Select top features based on importance.
    ranked_features = importance_df['Feature'].tolist()
    selected_features, idx = [], 0

    for ranked_feat in ranked_features:
        if ranked_feat[5:] in candidate_feats:
            selected_features.append(ranked_feat[5:])
    assert len(selected_features) >= params.rf_suggestion_budget, \
        f"Number of selected features {len(selected_features)} should be greater than random forest budget {params.rf_suggestion_budget}."

    # Save the selected features to a JSON file.
    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    with open(rf_suggestion_file, "w", encoding="utf-8") as f:
        json.dump(selected_features, f)

    return selected_features[:params.rf_suggestion_budget]


def suggest_by_llm(iter_num: int,
                   accs: list,
                   atts: list,
                   data_sample: pd.DataFrame,
                   candidate_feats: list,
                   params: SEParams) -> list:
    # Load the LLM cache if it exists.
    llm_suggestion_file = f"{params.sel_llm_suggestion_name}_{iter_num}.json"
    if os.path.exists(llm_suggestion_file):
        logger.info("Loading LLM suggested features from cache.")
        with open(llm_suggestion_file, "r") as f:
            return json.load(f)[:params.llm_suggestion_budget]

    # Load the metadata and the sampled data.
    with open(params.metadata_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    with open(params.meta_attr_path, "r", encoding="utf-8") as f:
        meta_attrs_str = f.read()
    
    data_samples_str = data_sample.to_csv(index=False)

    # Prepare the prev attrs and accs.
    atts_accs = pd.DataFrame({
        "previous_selected_features": atts,
        "accuracy": accs
    })
    atts_accs_str = atts_accs.to_csv(index=False)

    # Prepare the prompt for feature suggestion.
    suggestion_prompt = prompts.PROMPTS["SUGGEST"].format(
        metadata=metadata_str,
        meta_attrs=meta_attrs_str,
        data_samples=data_samples_str,
        atts_accs=atts_accs_str,
        target=params.target,
        domain=str(candidate_feats),
    )

    resp = common.chat(prompt=suggestion_prompt, 
                       model=params.llm_model, 
                       api_key=params.llm_api_key, 
                       model_base_url=params.llm_base_url,
                       seed=params.random_seed,
                       response_format={"type": "json_object"})

    resp_content = resp.choices[0].message.content

    # Write the aggregation operatoins to a file.
    if not os.path.exists(params.selection_home):
        os.makedirs(params.selection_home)
    with open(llm_suggestion_file, "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.loads(resp_content)[:params.llm_suggestion_budget]


def feature_suggestion(iter_num: int,
                       accs: list,
                       atts: list,
                       data_sample: pd.DataFrame,
                       candidate_feats: list,
                       params: SEParams) -> list:
    rf_suggested_features = suggest_by_random_forest(
        iter_num=iter_num,
        data_sample=data_sample,
        candidate_feats=candidate_feats,
        params=params
    )
    logger.info(f"Iteration {iter_num}: RF suggested features: {rf_suggested_features}")

    llm_suggested_features = suggest_by_llm(
        iter_num=iter_num,
        accs=accs,
        atts=atts,
        data_sample=data_sample,
        candidate_feats=candidate_feats,
        params=params
    )

    logger.info(f"Iteration {iter_num}: LLM suggested features: {llm_suggested_features}")

    return list(set(rf_suggested_features).union(set(llm_suggested_features)))


def feature_selection(iter_num: int,
                      prev_acc: float,
                      qualified_aug_data: pd.DataFrame,
                      current_view: list,
                      suggested_candidates: list,
                      params: SEParams) -> tuple[str, float, pd.Series]:

    # Initialize the KFold.
    kf = KFold(n_splits=params.num_folds, shuffle=True, random_state=params.random_seed)
    
    acc_threshold, selected_feature, loss_series = prev_acc, None, None
    for cand_feat in suggested_candidates:
        assert cand_feat in qualified_aug_data.columns, \
            f"Candidate feature {cand_feat} not in qualified augmented data columns."
        
        # Project the qualified_aug_data.
        train_data = qualified_aug_data[current_view + [cand_feat]]
        
        # Perform k-fold validation.
        scores, losses = [], []
        for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
            logger.info(f"Processing fold {fold + 1}/{params.num_folds} in iteraton {iter_num} for feature {cand_feat}")
            
            train_df = train_data.iloc[train_idx]
            val_df = train_data.iloc[val_idx]
            
            model_path = f"{params.sel_eval_model_name}_{iter_num}_{fold}_{cand_feat}"
            if os.path.exists(model_path):
                logger.info(f"Loading predictor from {model_path}")
                predictor = TabularPredictor.load(model_path)
            else:
                if params.enable_hpo:
                    predictor = TabularPredictor(
                        label=params.target,
                        eval_metric=params.eval_metric,
                        path=model_path,
                        verbosity=0,
                    ).fit(
                        train_data=train_df,
                        hyperparameters={params.ml_model_shortname: params.ml_model_config["std"]},
                        presets="best_quality")
                else:
                    predictor = TabularPredictor(
                        label=params.target,
                        eval_metric=params.eval_metric,
                        path=model_path,
                        verbosity=0,
                    ).fit(
                        train_data=train_df,
                        hyperparameters={params.ml_model_shortname: params.ml_model_config["std"]})
            performance = predictor.evaluate(val_df)
            scores.append(performance[params.eval_metric])

            # Collect its loss.
            predict_prob = predictor.predict_proba(data=val_df)
            predict_prob = predict_prob.replace(0, 1e-2)
            predict_prob["class"] = val_df[params.target]
            predict_prob["idx"] = val_idx
            predict_prob["loss"] = predict_prob.apply(
                lambda row: -np.log(row[row["class"]]), axis=1
            )
            predict_prob["softmax_loss"] = np.exp(predict_prob["loss"]) / \
                np.sum(np.exp(predict_prob["loss"]))
            losses.append(predict_prob)
        
        current_round_acc = np.mean(scores)
        if current_round_acc <= acc_threshold:
            logger.info(f"Adding {cand_feat} dose not improve the accuracy: {current_round_acc} < {acc_threshold}")
            continue
        
        acc_threshold = current_round_acc
        selected_feature = cand_feat
        
        # Stack losses vertically.
        stacked_losses = \
            pd.concat(losses, axis=0, ignore_index=True).sort_values(by="idx", ascending=True).reset_index(drop=True)
        assert (stacked_losses["idx"] == stacked_losses.index).all(), f"Invalid data split of cross validation."

        loss_series = stacked_losses["softmax_loss"]

    logger.info(f"In iter {iter_num}, we pick {selected_feature} with accuracy {acc_threshold}")
    return (selected_feature, acc_threshold, loss_series)


def feature_selection_lasso(iter_num: int,
                             prev_acc: float,
                             qualified_aug_data: pd.DataFrame,
                             base_schema: list,
                             suggested_candidates: list,
                             params: SEParams) -> tuple[str, float, pd.Series]:

    lasso_card = iter_num + 1
    assert 0 < lasso_card <= params.selection_budget, f"Invalid lasso card {lasso_card}."

    # Feature selecton via LASSO.
    X = qualified_aug_data[base_schema + suggested_candidates].drop(columns=[params.target])
    y = qualified_aug_data[params.target]
    
    # Encode categorical feature to numerical feature.
    categorical_columns = X.select_dtypes(include=['object', 'category']).columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), 
            categorical_columns)
        ],
        remainder='passthrough'  # Leave other columns unchanged
    )

    # Construct the LR input
    X_transformed = preprocessor.fit_transform(X)
    y = y.to_numpy()

    clf = LogisticRegression(
        random_state=42,
        penalty='l1',
        solver='saga',
        C=1.0,
        max_iter=1024,
    ).fit(X_transformed, y)

    coefs = clf.coef_[0]  # For multiclass, this will be a 2D array
    coef_df = pd.DataFrame({
        'feature': X.columns,
        'coefficient': coefs
    })
    coef_df.sort_values(by='coefficient', key=abs, ascending=False, inplace=True)

    # Select `lasso_card` features based on the absolute value of coefficients.
    selected_features = []
    for f in coef_df['feature'].tolist():
        if f in suggested_candidates:
            selected_features.append(f)
            if len(selected_features) >= lasso_card:
                break


    # Initialize the KFold.
    kf = KFold(n_splits=params.num_folds, shuffle=True, random_state=params.random_seed)
    projected_df = qualified_aug_data[base_schema + selected_features]
    scores, losses = [], []
    for fold, (train_idx, val_idx) in enumerate(kf.split(projected_df)):
        logger.info(f"Processing fold {fold + 1}/{params.num_folds} in iteraton {iter_num}")

        train_df = projected_df.iloc[train_idx]
        val_df = projected_df.iloc[val_idx]

        model_path = f"{params.sel_eval_model_name}_{iter_num}_{fold}"
        if os.path.exists(model_path):
            logger.info(f"Loading predictor from {model_path}")
            predictor = TabularPredictor.load(model_path)
        else:
            if params.enable_hpo:
                predictor = TabularPredictor(
                    label=params.target,
                    eval_metric=params.eval_metric,
                    path=model_path,
                    verbosity=0,
                ).fit(
                    train_data=train_df,
                    hyperparameters={params.ml_model_shortname: params.ml_model_config["std"]},
                    presets="best_quality")
            else:
                predictor = TabularPredictor(
                    label=params.target,
                    eval_metric=params.eval_metric,
                    path=model_path,
                    verbosity=0,
                ).fit(
                    train_data=train_df,
                    hyperparameters={params.ml_model_shortname: params.ml_model_config["std"]})
        performance = predictor.evaluate(val_df)
        scores.append(performance[params.eval_metric])

        # Collect its loss.
        predict_prob = predictor.predict_proba(data=val_df)
        predict_prob = predict_prob.replace(0, 1e-2)
        predict_prob["class"] = val_df[params.target]
        predict_prob["idx"] = val_idx
        predict_prob["loss"] = predict_prob.apply(
            lambda row: -np.log(row[row["class"]]), axis=1
        )
        predict_prob["softmax_loss"] = np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))
        losses.append(predict_prob)

    current_round_acc = np.mean(scores)
    # Stack losses vertically.
    stacked_losses = \
        pd.concat(losses, axis=0, ignore_index=True).sort_values(by="idx", ascending=True).reset_index(drop=True)
    assert (stacked_losses["idx"] == stacked_losses.index).all(), f"Invalid data split of cross validation."

    loss_series = stacked_losses["softmax_loss"]

    return selected_features, current_round_acc, loss_series



def cross_validation(iter_num: int,
                     qualified_aug_data: pd.DataFrame,
                     data_schema: list,
                     params: SEParams) -> tuple[float, pd.Series]:

    # Initialize the KFold.
    kf = KFold(n_splits=params.num_folds, shuffle=True, random_state=params.random_seed)
    projected_df = qualified_aug_data[data_schema]
    scores, losses = [], []
    for fold, (train_idx, val_idx) in enumerate(kf.split(projected_df)):
        logger.info(f"Processing fold {fold + 1}/{params.num_folds} in iteraton {iter_num}")

        train_df = projected_df.iloc[train_idx]
        val_df = projected_df.iloc[val_idx]

        model_path = f"{params.sel_eval_model_name}_{iter_num}_{fold}"
        if os.path.exists(model_path):
            logger.info(f"Loading predictor from {model_path}")
            predictor = TabularPredictor.load(model_path)
        else:
            if params.enable_hpo:
                predictor = TabularPredictor(
                    label=params.target,
                    eval_metric=params.eval_metric,
                    path=model_path,
                    verbosity=0,
                ).fit(
                    train_data=train_df,
                    hyperparameters={params.ml_model_shortname: params.ml_model_config["std"]},
                    presets="best_quality")
            else:
                predictor = TabularPredictor(
                    label=params.target,
                    eval_metric=params.eval_metric,
                    path=model_path,
                    verbosity=0,
                ).fit(
                    train_data=train_df,
                    hyperparameters={params.ml_model_shortname: params.ml_model_config["std"]})
        performance = predictor.evaluate(val_df)
        scores.append(performance[params.eval_metric])

        # Collect its loss.
        predict_prob = predictor.predict_proba(data=val_df)
        predict_prob = predict_prob.replace(0, 1e-2)
        predict_prob["class"] = val_df[params.target]
        predict_prob["idx"] = val_idx
        predict_prob["loss"] = predict_prob.apply(
            lambda row: -np.log(row[row["class"]]), axis=1
        )
        predict_prob["softmax_loss"] = np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))
        losses.append(predict_prob)

    current_round_acc = np.mean(scores)
    # Stack losses vertically.
    stacked_losses = \
        pd.concat(losses, axis=0, ignore_index=True).sort_values(by="idx", ascending=True).reset_index(drop=True)
    assert (stacked_losses["idx"] == stacked_losses.index).all(), f"Invalid data split of cross validation."

    loss_series = stacked_losses["softmax_loss"]

    return current_round_acc, loss_series


def lasso_selection(iter_num: int,
                    qualified_aug_data: pd.DataFrame,
                    base_schema: list,
                    suggested_candidates: list,
                    params: SEParams) -> list:

    lasso_card = iter_num + 1
    assert 0 < lasso_card <= params.selection_budget, f"Invalid lasso card {lasso_card}."

    # Feature selecton via LASSO.
    qualified_aug_data.dropna(inplace=True)
    assert len(qualified_aug_data) > 100

    X = qualified_aug_data[base_schema + suggested_candidates].drop(columns=[params.target])
    y = qualified_aug_data[params.target]
    
    # Encode categorical feature to numerical feature.
    categorical_columns = X.select_dtypes(include=['object', 'category']).columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1), 
            categorical_columns)
        ],
        remainder='passthrough'  # Leave other columns unchanged
    )

    # Construct the LR input
    X_transformed = preprocessor.fit_transform(X)
    y = y.to_numpy()

    clf = LogisticRegression(
        random_state=42,
        penalty='l1',
        solver='saga',
        C=1.0,
        max_iter=1024,
    ).fit(X_transformed, y)

    coefs = clf.coef_[0]  # For multiclass, this will be a 2D array
    coef_df = pd.DataFrame({
        'feature': X.columns,
        'coefficient': coefs
    })
    coef_df.sort_values(by='coefficient', key=abs, ascending=False, inplace=True)

    # Select `lasso_card` features based on the absolute value of coefficients.
    selected_features = []
    for f in coef_df['feature'].tolist():
        if f in suggested_candidates:
            selected_features.append(f)
            if len(selected_features) >= lasso_card:
                break


    return selected_features
