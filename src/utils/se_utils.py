#!/usr/bin/env python3

import os
import json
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import KFold
from . import prompts, common
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


"""
Generation phase:
"""

def sample_data_gen(hot_data: pd.DataFrame, 
                    dataset_name: str,
                    generation_tmp_home: str,
                    ml_model_home: str,
                    eval_metric: str, 
                    ml_model: str,
                    ml_model_shortname: str,
                    target: str, 
                    temperature: float, 
                    random_seed: int) -> pd.DataFrame:
    logger.info("Starting data generation...")

    assert target in hot_data.columns, f"Target {target} not in data columns."
    
    # Load the sampled data if it exists to avoid recomputation.
    sampled_data_path = os.path.join(generation_tmp_home, f"sampled.csv")
    if os.path.exists(sampled_data_path):
        logger.info(f"Loading sampled data from {sampled_data_path}")
        return pd.read_csv(sampled_data_path)

    # Train or load the predictor.
    ml_task_spec = f"{eval_metric}-{ml_model}-{temperature}-{random_seed}"
    ml_model_path = os.path.join(ml_model_home, ml_task_spec)
    if os.path.exists(ml_model_path):
        logger.info(f"Loading predictor from {ml_model_path}")
        predictor = TabularPredictor.load(ml_model_path)
    else:
        predictor = TabularPredictor(
            label=target, 
            eval_metric=eval_metric,
            path=os.path.join(ml_model_path)).fit(
                train_data=hot_data,
                hyperparameters={ml_model_shortname: {}})

    # Compute the prediction probabilities.
    predict_prob = predictor.predict_proba(data=hot_data, model=ml_model)
    
    # Preprocessing: remove 0s to avoid log(0) errors.
    predict_prob = predict_prob.replace(0, 1e-2)

    # Append the class label to the prediction probabilities.
    predict_prob["class"] = hot_data[target]

    # Compute the cross-entropy loss for each tuple.
    predict_prob["loss"] = predict_prob.apply(
        lambda row: -np.log(row[row["class"]]), axis=1)

    # Weighted softmax.
    predict_prob["loss"] *= temperature
    predict_prob["softmax_loss"] =  np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))

    # Accept-reject sampling.
    np.random.seed(random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs

    # Saved sampled data.
    if not os.path.exists(generation_tmp_home):
        os.makedirs(generation_tmp_home)
    sampled_data = hot_data[accept_vec]
    logger.info(f"Saving sampled data to {sampled_data_path}")
    sampled_data.to_csv(sampled_data_path, index=False)

    return sampled_data


def get_aggregation_operators(meta_data_path: str,
                              sampled_data: pd.DataFrame,
                              generation_tmp_home: str,
                              target: str,
                              aggregation_lower_bar: int,
                              llm: str,
                              api_key: str,
                              model_base_url: str,
                              random_seed: int) -> list:
    logger.info("Starting feature aggregation...")
    
    # Load the LLM cache if it exists.
    agg_operations_file = f"agg_operations-{llm}-{aggregation_lower_bar}.json"
    if os.path.exists(os.path.join(generation_tmp_home, agg_operations_file)):
        logger.info(f"Loading aggregation operations from {agg_operations_file}")
        with open(os.path.join(generation_tmp_home, agg_operations_file), "r") as f:
            agg_operations = json.load(f)
        return agg_operations

    # Load the metadata and sampled data.
    with open(meta_data_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    data_samples_str = sampled_data.to_csv(index=False)
    
    # Columns that are available for aggregation.
    agg_columns = sampled_data.columns.tolist().remove(target)

    # Prepare the prompt for feature aggregation.
    agg_prompt = prompts.PROMPTS["FEAT_AGG"].format(
        metadata=metadata_str,
        data_samples=data_samples_str,
        target=target,
        min_length=aggregation_lower_bar,
        domain=str(agg_columns),
    )

    # Call the LLM for attribute aggregation.
    resp = common.chat(prompt=agg_prompt, 
                       model=llm, 
                       api_key=api_key, 
                       model_base_url=model_base_url,
                       seed=random_seed,
                       response_format={"type": "json_object"})
    resp_content = resp.choices[0].message.content

    # Write the aggregation operations to a file.
    if not os.path.exists(generation_tmp_home):
        os.makedirs(generation_tmp_home)
    with open(os.path.join(generation_tmp_home, agg_operations_file), 
        "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.loads(resp_content)


def transform(df: pd.DataFrame, 
              feature_specs: list,
              generation_tmp_home: str) -> (pd.DataFrame, list):

    result_df = df.copy()
    new_features = []

    # Transform for each feature spec.
    for spec in feature_specs:
        name = spec.get("name")
        lambda_str = spec.get("lambda")

        if not name or not lambda_str:
            logger.warning(f"Skipping invalid spec: {spec}")
            continue
        
        try:
            # Evaluate the lambda string safely
            func = eval(lambda_str, {"np": np, "pd": pd})
            
            # Apply the lambda function to the DataFrame
            result = func(df)
            
            # If the result is a valid Series, assign it to the result_df
            if isinstance(result, pd.Series):
                result_df[name] = result
                new_features.append(name)
                logger.info(f"Feature '{name}' added successfully.")
            else:
                logger.warning(f"Feature '{name}' did not return a Series.")
        
        except Exception as e:
            logger.warning(f"Failed to compute feature '{name}': {e}")
            continue

    # Persistency.
    if not os.path.exists(generation_tmp_home):
        os.makedirs(generation_tmp_home)
    result_df.to_csv(os.path.join(generation_tmp_home, "agg_data.csv"), index=False)
    
    return result_df, new_features


def compute_mi(df: pd.DataFrame,
               feature: str,
               target: str) -> float:

    def mi_cat_cat(cat_x: pd.Series, cat_y: pd.Series) -> float:
        return mutual_info_score(cat_x.astype("category").cat.codes, 
                                 cat_y.astype("category").cat.codes)
    
    def mi_num_cat(num_x: pd.Series, cat_y: pd.Series) -> float:
        return mutual_info_classif(
            num_x.values.reshape(-1, 1),
            cat_y.astype("category").cat.codes,
            discrete_features=False  # feature is numerical
        )[0]

    def mi_num_num(num_x: pd.Series, num_y: pd.Series) -> float:
        return mutual_info_regression(
            num_x.values.reshape(-1, 1), 
            num_y.values, 
            discrete_features=False
        )[0]

    assert feature in df.columns, f"Feature {feature} not in data columns."
    assert target in df.columns, f"Target {target} not in data columns."


    # Determine the type of variables.
    feature_type, target_type = "cat", "cat"
    if pd.api.types.is_numeric_dtype(df[feature]):
        n_unique = df[feature].nunique(dropna=False)
        # TODO: The determination of categorical variables is hardcoded here.
        if n_unique >= 20 and n_unique / len(df) >= 0.05:
            feature_type = "num"
    if pd.api.types.is_numeric_dtype(df[target]):
        n_unique = df[target].nunique(dropna=False)
        # TODO: The determination of categorical variables is hardcoded here.
        if n_unique >= 20 and n_unique / len(df) >= 0.05:
            target_type = "num"
    
    
    # Compute the mutual information.
    if feature_type == "cat" and target_type == "cat":
        return mi_cat_cat(df[feature], df[target])
    elif feature_type == "num" and target_type == "num":
        return mi_num_num(df[feature], df[target])
    elif feature_type == "num" and target_type == "cat":
        return mi_num_cat(df[feature], df[target])
    elif feature_type == "cat" and target_type == "num":
        return mi_num_cat(df[target], df[feature])
    else:
        raise ValueError(f"Unsupported feature/target types: {feature_type}, {target_type}")
        

def compute_cmi(df: pd.DataFrame, 
                feature: str,
                target: str,
                cond: list) -> float:

    """
    CMI(feature; target | cond) :=
        MI(feature; target) - 
        1/|cond| * sum_{c in cond} MI(feature; c)

    This is an approximation and can be negative.
    """

    cmi = compute_mi(df=df, feature=feature, target=target)
    bias = 0
    for c in cond:
        bias += compute_mi(df=df, feature=feature, target=c)
    bias /= len(cond)
    cmi -= bias

    return cmi

def perfilter(df: pd.DataFrame,
              base_features: list,
              cand_features: list,
              target: str,
              selection_budget: int,
              epsilon: int) -> list:
    logger.info("Starting feature prefiltering...")

    assert len(cand_features) >= selection_budget, \
        f"Number of candidate features {len(cand_features)} should be greater than selection budget {selection_budget}."
    assert target in df.columns, f"Target {target} not in data columns."

    qualified_features = []
    top_m_cmis = []
    top_m_avg_cmi = None

    while True:
        # Compute the candidate with the highest CMI with the target.
        highest_cmi, best_feat = -np.inf, None
        for feat in cand_features:
            cond = base_features + qualified_features
            cmi = compute_cmi(df=df, feature=feat, target=target, cond=cond)
            if cmi > highest_cmi:
                highest_cmi = cmi
                best_feat = feat
        assert best_feat is not None, "No candidate feature found."

        if len(qualified_features) <= selection_budget:
            # Select the greatest feature.
            qualified_features.append(best_feat)
            top_m_cmis.append(highest_cmi)
            cand_features.remove(best_feat)
            logger.info(f"Picked candidate feature: {best_feat}, CMI: {highest_cmi}")

            # Compute the average CMI of the top m features.
            if len(top_m_cmis) == selection_budget:
                top_m_avg_cmi = np.mean(top_m_cmis)
            continue
        
        # When the selection budget is reached, check the return condition.
        if highest_cmi >= top_m_avg_cmi / epsilon:
            qualified_features.append(best_feat)
            cand_features.remove(best_feat)
            logger.info(f"Selected candidate feature: {best_feat}, CMI: {highest_cmi}")
        else:
            logger.info(f"Prefiltering terminated with qualified features: {str(qualified_features)}")
            break

    # Return the selected candidate features
    return qualified_features


"""
Selection phase:
"""

def sample_data_sel(hot_data: pd.DataFrame, 
                    loss_table: pd.DataFrame,
                    random_seed: int,
                    temperature: float,
                    max_sample_size: int,
                    iter_num: int,
                    selection_tmp_home: str) -> pd.DataFrame:
    """
    The loss_table is either None or a DataFrame with 
      the loss of each tuple in each evaluation round.

    The loss_table contains two columns:
      - loss: the current round loss.
      - avg: the average loss across all previous rounds.
    """
    
    # Accept-reject sampling.
    np.random.seed(random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    loss = None
    sampled_data_path = os.path.join(selection_tmp_home, f"sampled_{iter_num}.csv")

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
        loss_table['score'] = np.exp(temperature * (loss_table['loss'] + loss_table['avg']))
        sum_score = loss_table['score'].sum()
        loss = loss_table['score'] / sum_score

        # Update average loss.
        loss_table['avg'] = \
            (loss_table['avg'] * (iter_num - 1) + loss_table['loss']) / iter_num
    

    accept_vec = random_indicators < loss

    # Data sampling.
    sampled_data = hot_data[accept_vec]
    # Clip the sampled data to fit the max sample size.
    if len(sampled_data) > max_sample_size:
        sampled_data = sampled_data.sample(n=max_sample_size, random_state=random_seed)

    if not os.path.exists(selection_tmp_home):
        os.makedirs(selection_tmp_home)
    sampled_data.to_csv(sampled_data_path, index=False)
    logger.info(f"Saved sampled data to {sampled_data_path}")

    return sampled_data


def suggest_by_random_forest(iter_num: int,
                             data_sample: pd.DataFrame,
                             candidate_feats: list,
                             target: str,
                             random_seed: int,
                             n_random_forest_estimators: int,
                             random_forest_budget: int,
                             selection_tmp_home: int) -> list:
    # Load the RF cache if it exists.
    if os.path.exists(os.path.join(selection_tmp_home, 
        f"rf_suggested_features_{iter_num}.json")):
        logger.info("Loading RF suggested features from cache.")
        with open(os.path.join(selection_tmp_home, 
            f"rf_suggested_features_{iter_num}.json"), "r") as f:
            return json.load(f)[:random_forest_budget]

    assert target in data_sample.columns, f"Target {target} not in data columns."
    assert len(candidate_feats) >= random_forest_budget, \
        f"Number of candidate features {len(candidate_feats)} should be greater than random forest budget {random_forest_budget}."
    for feat in candidate_feats:
        assert feat in data_sample.columns, f"Candidate feature {feat} not in data columns."
    
    # Construct the data and label.
    X = data_sample.copy().drop(columns=[target])
    y = pd.Series(data_sample[target])

    # Split the dataset.
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=random_seed)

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
        ("clf", RandomForestClassifier(random_state=random_seed))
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
    assert len(selected_features) >= random_forest_budget, \
        f"Number of selected features {len(selected_features)} should be greater than random forest budget {random_forest_budget}."

    # Save the selected features to a JSON file.
    with open(os.path.join(selection_tmp_home, 
        f"rf_suggested_features_{iter_num}.json"), "w", encoding="utf-8") as f:
        json.dump(selected_features, f)

    return selected_features[:random_forest_budget]


def suggest_by_llm(iter_num: int,
                   data_sample: pd.DataFrame,
                   candidate_feats: list,
                   target: str,
                   meta_data_path: str,
                   random_seed: int,
                   llm_budget: int,
                   llm: str,
                   api_key: str,
                   model_base_url: str,
                   selection_tmp_home: str) -> list:
    # Load the LLM cache if it exists.
    if os.path.exists(os.path.join(selection_tmp_home, 
        f"llm_suggested_features_{iter_num}.json")):
        logger.info("Loading LLM suggested features from cache.")
        with open(os.path.join(selection_tmp_home, 
            f"llm_suggested_features_{iter_num}.json"), "r") as f:
            return json.load(f)[:llm_budget]

    # Load the metadata and the sampled data.
    with open(meta_data_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    data_samples_str = data_sample.to_csv(index=False)

    # Prepare the prompt for feature suggestion.
    suggestion_prompt = prompts.PROMPTS["SUGGEST"].format(
        metadata=metadata_str,
        data_samples="xxx",
        target=target,
        domain=str(candidate_feats),
    )

    resp = common.chat(prompt=suggestion_prompt, 
                       model=llm, 
                       api_key=api_key, 
                       model_base_url=model_base_url,
                       seed=random_seed,
                       response_format={"type": "json_object"})

    resp_content = resp.choices[0].message.content

    # Write the aggregation operatoins to a file.
    if not os.path.exists(selection_tmp_home):
        os.makedirs(selection_tmp_home)
    with open(os.path.join(selection_tmp_home, 
        f"llm_suggested_features_{iter_num}.json"),
            "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.loads(resp_content)[:llm_budget]


def feature_suggestion(iter_num: int,
                       data_sample: pd.DataFrame,
                       candidate_feats: list,
                       target: str,
                       meta_data_path: str,
                       random_seed: int,
                       n_random_forest_estimators: int,
                       random_forest_budget: int,
                       llm_budget: int,
                       llm: str,
                       api_key: str,
                       model_base_url: str,
                       selection_tmp_home: str) -> list:
    rf_suggested_features = suggest_by_random_forest(
        iter_num=iter_num,
        data_sample=data_sample,
        candidate_feats=candidate_feats,
        target=target,
        random_seed=random_seed,
        n_random_forest_estimators=n_random_forest_estimators,
        random_forest_budget=random_forest_budget,
        selection_tmp_home=selection_tmp_home
    )
    logger.info(f"RF suggested features: {rf_suggested_features}")

    llm_suggested_features = suggest_by_llm(
        iter_num=iter_num,
        data_sample=data_sample,
        candidate_feats=candidate_feats,
        target=target,
        meta_data_path=meta_data_path,
        random_seed=random_seed,
        llm_budget=llm_budget,
        llm=llm,
        api_key=api_key,
        model_base_url=model_base_url,
        selection_tmp_home=selection_tmp_home
    )

    logger.info(f"LLM suggested features: {llm_suggested_features}")

    return rf_suggested_features + llm_suggested_features


def feature_selection(iter_num: int,
                      dataset_name: str,
                      prev_acc: list,
                      qualified_aug_data: pd.DataFrame,
                      current_view: list,
                      target: str,
                      suggested_candidates: list,
                      num_folds: int,
                      random_seed: int,
                      ml_model: str,
                      ml_model_shortname: str,
                      eval_metric: str,
                      ml_model_home: str,
                      selection_tmp_home: str) -> (str, float, pd.Series):

    # Initialize the KFold.
    kf = KFold(n_splits=num_folds, shuffle=True, random_state=random_seed)
    
    acc_threshold, selected_feature, loss_series = prev_acc, None, None
    for cand_feat in suggested_candidates:
        assert cand_feat in qualified_aug_data.columns, \
            f"Candidate feature {cand_feat} not in qualified augmented data columns."
        
        # Project the qualified_aug_data.
        train_data = qualified_aug_data[current_view + [cand_feat]]
        
        # Perform k-fold validation.
        scores, losses = [], []
        for fold, (train_idx, val_idx) in enumerate(kf.split(train_data)):
            logger.info(f"Processing fold {fold + 1}/{num_folds} in iteraton {iter_num} for feature {cand_feat}")
            
            train_df = train_data.iloc[train_idx]
            val_df = train_data.iloc[val_idx]
            
            pred_task_spec = f"{dataset_name}_{ml_model}_{iter_num}_{fold}_{cand_feat}"
            model_path = os.path.join(ml_model_home, pred_task_spec)
            if os.path.exists(model_path):
                logger.info(f"Loading predictor from {model_path}")
                predictor = TabularPredictor.load(model_path)
            else:
                predictor = TabularPredictor(
                    label=target,
                    eval_metric=eval_metric,
                    path=model_path,
                ).fit(
                    train_data=train_df,
                    hyperparameters={ml_model_shortname: {}})
            performance = predictor.evaluate(val_df)
            scores.append(performance[eval_metric])

            # Collect its loss.
            predict_prob = predictor.predict_proba(data=val_df, model=ml_model)
            predict_prob = predict_prob.replace(0, 1e-2)
            predict_prob["class"] = val_df[target]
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
