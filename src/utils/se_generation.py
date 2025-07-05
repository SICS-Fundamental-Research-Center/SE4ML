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
from sklearn.metrics.cluster import adjusted_mutual_info_score
from sklearn.metrics.cluster import normalized_mutual_info_score
from scipy.stats import entropy
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.model_selection import train_test_split
from sklearn.compose import make_column_selector as selector
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import KFold
from . import prompts, common, SEParams
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def sample_data(hot_data: pd.DataFrame, 
                # hot_binned_data: pd.DataFrame,
                params: SEParams) -> pd.DataFrame:
    logger.info("Starting data generation...")

    # Integrety checks.
    assert params.target in hot_data.columns, \
        f"Target {params.target} not in data columns."
    
    # Load the sampled data if it exists to avoid recomputation.
    if os.path.exists(params.gen_sampled_data_file) and \
        os.path.exists(params.gen_sampled_binned_data_file):
        logger.info(f"Loading sampled data from {params.gen_sampled_data_file}")
        logger.info(f"Loading sampled binned data from {params.gen_sampled_binned_data_file}")
        return pd.read_csv(params.gen_sampled_data_file), \
            pd.read_csv(params.gen_sampled_binned_data_file)

    # Project the hot data to the base schema.
    hot_data_proj = hot_data[params.base_schema].copy()
    if len(hot_data_proj.columns) <= 1:  
        # The case when the base schema contains only the target column.
        logger.info("Base schema contains only the target column. Random sampling will be performed.")
        hot_data_sample = hot_data.sample(frac=0.1, random_state=params.random_seed)
        # Clip the sampled data to fit the max sample size.
        if len(hot_data_sample) > params.max_sample_size:
            hot_data_sample = hot_data_sample.sample(n=params.max_sample_size, random_state=params.random_seed)
        hot_data_sample.reset_index(drop=True, inplace=True)

        if not os.path.exists(params.generation_home):
            os.makedirs(params.generation_home)
        hot_data_sample.to_csv(params.gen_sampled_data_file, index=False)
        logger.info(f"Saved sampled data to {params.gen_sampled_data_file}")

        return hot_data_sample


    # Train or load the predictor.
    if os.path.exists(params.gen_sampling_ml_model_path):
        logger.info(f"Loading predictor from {params.gen_sampling_ml_model_path}")
        predictor = TabularPredictor.load(params.gen_sampling_ml_model_path)
    else:
        # Remove the PK from the current training schema.
        training_schema = hot_data_proj.columns.tolist().copy()
        for k in params.pk:
            if k in training_schema:
                training_schema.remove(k)

        predictor = TabularPredictor(
            label=params.target, 
            eval_metric=params.eval_metric,
            path=params.gen_sampling_ml_model_path,
            verbosity=0).fit(
                train_data=hot_data_proj[training_schema],
                hyperparameters={params.ml_model_shortname: params.ml_model_config["lite"]})


    # Compute the prediction probabilities.
    predict_prob = predictor.predict_proba(data=hot_data_proj)
    
    # Preprocessing: remove 0s to avoid log(0) errors.
    predict_prob = predict_prob.replace(0, 1e-2)

    # Append the class label to the prediction probabilities.
    predict_prob["class"] = hot_data[params.target]

    # Compute the cross-entropy loss for each tuple.
    predict_prob["loss"] = predict_prob.apply(
        lambda row: -np.log(row[row["class"]]), axis=1)


    # Weighted softmax.
    predict_prob["loss"] *= params.gen_sampling_temperature
    predict_prob["softmax_loss"] =  np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))

    # Accept-reject sampling.
    np.random.seed(params.random_seed)
    random_indicators = np.random.rand(len(hot_data))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs
    logger.info(tuple_probs)

    sampled_data = hot_data[accept_vec]
    # Clip the sampled data to fit the max sample size.
    if len(sampled_data) > params.max_sample_size:
        sampled_data = sampled_data.sample(n=params.max_sample_size, random_state=params.random_seed)
    sampled_data.reset_index(drop=True, inplace=True)

    # Saved sampled data.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    sampled_data.to_csv(params.gen_sampled_data_file, index=False)
    logger.info(f"Saved sampled data to {params.gen_sampled_data_file}")

    return sampled_data


def external_feat_extraction( 
    sampled_data: pd.DataFrame, 
    params: SEParams) -> list:

    """
    I(Y;X|R) = I(Y;X,R) - I(Y;R)

    I(Y;X|R) := I(Y;X) - sum(I(Y;Xi \in R)) / |R|
    """

    # Check whether the external features file exists.
    if os.path.exists(params.gen_ext_feat_file):
        logger.info(f"Loading external features from {params.gen_ext_feat_file}")
        with open(params.gen_ext_feat_file, "r") as f:
            extracted_feats = json.load(f)
            return extracted_feats

    assert len(params.base_schema) >= 1, f"invalid base schema: {params.base_schema}"
    ext_feats = list(set(sampled_data.columns.tolist()) - set(params.base_schema))
    base_feats = list(set(params.base_schema) - set([params.target]))


    extracted_features = []
        
    for ext_feat in ext_feats:
        I_YX = adjusted_mutual_info_score(
            sampled_data[ext_feat].replace([np.inf, -np.inf], 0).fillna(0),
            sampled_data[params.target].values.ravel()
        )

        for base_feat in base_feats:
            I_YX -= adjusted_mutual_info_score(
                sampled_data[ext_feat].replace([np.inf, -np.inf], 0).fillna(0),
                sampled_data[base_feat].values.ravel()
            ) / len(base_feats)

        if I_YX > params.null_test_threshold:
            extracted_features.append(ext_feat)
            logger.info(f"Extracted feature {ext_feat} with I(Y;X|R) = {I_YX:.4f}")
        else:
            logger.info(f"Feature {ext_feat} rejected with I(Y;X|R) = {I_YX:.4f}")


    # Save the extracted features.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_ext_feat_file, "w", encoding="utf-8") as f:
        json.dump(extracted_features, f)

    return extracted_features



def get_aggregation_operators(sampled_data: pd.DataFrame,
                              data_schema: list,
                              params: SEParams) -> list:
    logger.info("Starting feature aggregation...")
    
    # Load the LLM cache if it exists.
    if os.path.exists(params.gen_agg_ops_file):
        logger.info(f"Loading aggregation operations from {params.gen_agg_ops_file}")
        with open(params.gen_agg_ops_file, "r") as f:
            agg_operations = json.load(f)
        return agg_operations

    # Load the metadata and sampled data.
    with open(params.metadata_path, "r", encoding="utf-8") as f:
        metadata_str = f.read()
    with open(params.meta_attr_path, "r") as f:
        meta_attrs_str = f.read()
    data_samples_str = sampled_data[data_schema+[params.target]].to_csv(index=False)
    
    # Columns that are available for aggregation.
    agg_columns = data_schema
    if params.target in agg_columns:
        agg_columns.remove(params.target)
    for col in params.pk:
        if col in agg_columns:
            agg_columns.remove(col)

    # Prepare the prompt for feature aggregation.
    agg_prompt = prompts.PROMPTS["FEAT_AGG"].format(
        metadata=metadata_str,
        meta_attrs=meta_attrs_str,
        data_samples=data_samples_str,
        target=params.target,
        min_length=params.aggregation_lower_bar,
        domain=str(agg_columns),
    )

    # Call the LLM for attribute aggregation.
    resp = common.chat(prompt=agg_prompt, 
                       model=params.llm_model, 
                       api_key=params.llm_api_key, 
                       model_base_url=params.llm_base_url,
                       seed=params.random_seed,
                       response_format={"type": "json_object"})
    resp_content = resp.choices[0].message.content

    # Write the aggregation operations to a file.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_agg_ops_file, "w", encoding="utf-8") as f:
        f.write(resp_content)

    return json.loads(resp_content)


def transform(df: pd.DataFrame, 
              data_schema: list,
              feature_specs: list,
              tag: str,
              params: SEParams) -> tuple[pd.DataFrame, list]:
    
    aug_file_name = f"{params.gen_agg_data_name}_{tag}.csv"
    # Load the aggregated data if it exists to avoid recomputation.
    if os.path.exists(aug_file_name):
        logger.info(f"Loading aggregated data from {aug_file_name}")
        gen_agg_data = pd.read_csv(aug_file_name)
        new_features = list(set(gen_agg_data.columns) - set(df.columns))
        return gen_agg_data, new_features

    result_df = df[data_schema].copy()
    new_features = []

    # Transform for each feature spec.
    for spec in feature_specs:
        name = spec.get("name")
        lambda_str = spec.get("lambda")

        if not name or not lambda_str:
            logger.warning(f"Skipping invalid spec: {spec}")
            continue
        
        try:
            # If the operator considers the target, skip it.
            if f"df[\'{params.target}\']" in lambda_str or \
                f"df[\"{params.target}\"]" in lambda_str:
                logger.warning(f"Skipping feature '{name}' that considers target.")
                continue

            # Evaluate the lambda string safely
            func = eval(lambda_str, {"np": np, "pd": pd})
            
            # Apply the lambda function to the DataFrame
            result = func(df)
            
            # If the result is a valid Series, assign it to the result_df
            if isinstance(result, pd.Series):
                result_df[name] = result

                # Fillna
                if pd.api.types.is_numeric_dtype(result):
                    result_df[name].fillna(-1e9, inplace=True)
                else:
                    result_df[name].fillna("NA", inplace=True)

                if result.dtype == "object" or result.dtype.name == "category":
                    result_df[name] = result_df[name].astype("category")
                    result_df[name] = result_df[name].cat.codes
                    result_df[name] = result_df[name].astype("category")

                new_features.append(name)
                logger.info(f"Feature '{name}' added successfully.")
            else:
                logger.warning(f"Feature '{name}' did not return a Series.")
        
        except Exception as e:
            logger.warning(f"Failed to compute feature '{name}': {e}")
            continue

    # Store the aggregated data.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    result_df.to_csv(aug_file_name, index=False)
    logger.info(f"Saved aggregated data to {aug_file_name}")
    
    return result_df, new_features


def compute_normalized_mutual_info(
        df: pd.DataFrame,
        feature: str,
        target: str,
        bins: int) -> float:

    def is_discrete(series):
        return series.dtype == "object" or series.dtype.name == "category"

    def est_entropy(x):
        if is_discrete(pd.Series(x)):
            p = pd.Series(x).value_counts(normalize=True)
        else:
            p = pd.Series(pd.cut(x, bins=bins)).value_counts(normalize=True)
        return entropy(p, base=2)
    
    if bins == 0:
        return normalized_mutual_info_score(
            df[feature].astype("category").cat.codes,
            df[target].astype("category").cat.codes.ravel()
        )

    X, Y = df[feature], df[target]
    assert not X.isna().any(), f"Feature {feature} contains NA values"
    assert not Y.isna().any(), f"Target {target} contains NA values"

    try:
        if is_discrete(X) and is_discrete(Y):
            # TODO: 1
            mi = mutual_info_score(X, Y) / np.log(2)
        elif is_discrete(Y):
            mi = mutual_info_classif(X.values.reshape(-1, 1), Y, discrete_features=True)[0] / np.log(2)
        elif is_discrete(X):
            Y = Y.astype("float32")
            mi = mutual_info_regression(X.values.reshape(-1, 1), Y, discrete_features=True)[0] / np.log(2)
        else:
            Y = Y.astype("float32")
            mi = mutual_info_regression(X.values.reshape(-1, 1), Y, discrete_features=False)[0] / np.log(2)
    except Exception as e:
        print("X is: ")
        print(feature)
        print(is_discrete(X))
        print("Y is:")
        print(target)
        print(is_discrete(Y))
        test_df = pd.DataFrame({
            feature: X,
            target: Y
        })
        test_df.to_csv("test_mi.csv", index=False)
        raise ValueError(f"Error computing mutual information: {e}")



    Hx = est_entropy(X)
    Hy = est_entropy(Y)
    nmi = mi / min(Hx, Hy) if min(Hx, Hy) > 0 else 0.0

    return nmi


def compute_mi(df: pd.DataFrame,
               feature: str,
               target: str) -> float:

    assert feature in df.columns, f"Feature {feature} not in data columns."
    assert target in df.columns, f"Target {target} not in data columns."

    # Compute the mutual information.
    return normalized_mutual_info_score(
        df[feature].astype("category").cat.codes,
        df[target].astype("category").cat.codes.ravel()
    )

        

def compute_cmi(df: pd.DataFrame, 
                feature: str,
                target: str,
                cond: list,
                num_bins: int,
                ref_dict: dict) -> tuple[float,dict]:

    """
    CMI(feature; target | cond) :=
        MI(feature; target) - 
        1/|cond| * sum_{c in cond} MI(feature; c)

    This is an approximation and can be negative.
    """

    mi_dict = {}

    # TODO: TEST compute normalized_mutual_info_score
    if (feature, target) not in ref_dict:
        cmi = compute_normalized_mutual_info(df=df, feature=feature, target=target, bins=num_bins)
        mi_dict[(feature, target)] = cmi
    else:
        cmi = ref_dict[(feature, target)]

    bias = 0
    for c in cond:
        if (feature, c) in ref_dict:
            norm_mi = ref_dict[(feature, c)]
        else:
            norm_mi = compute_normalized_mutual_info(df=df, feature=feature, target=c, bins=num_bins)
            mi_dict[(feature,c)] = norm_mi
        bias += norm_mi
    # TODO: len(cond) --> 2 (if binary)
    bias /= len(cond)
    cmi -= bias

    return cmi, mi_dict


def perfilter(df: pd.DataFrame,
              base_features: list,
              cand_features: list,
              params: SEParams) -> list:
    logger.info("Starting feature prefiltering...")

    # Load the prefiltered features if it exists to avoid recomputation.
    if os.path.exists(params.gen_prefiltering_file):
        logger.info(f"Loading prefiltered features from {params.gen_prefiltering_file}")
        with open(params.gen_prefiltering_file, "r") as f:
            return json.load(f)

    if len(cand_features) < params.selection_budget:
        logger.warning(
            f"Candidate features ({len(cand_features)}) less than selection budget ({params.selection_budget})."
        )
        return cand_features

    assert params.target in df.columns, \
        f"Target {params.target} not in data columns."

    qualified_features = []
    top_m_cmis = []
    top_m_avg_cmi = None

    mi_dict = {}

    while len(cand_features) > 0:
        # Compute the candidate with the highest CMI with the target.
        highest_cmi, best_feat = -np.inf, None
        for feat in cand_features:
            cond = base_features + qualified_features
            logger.info(f"Computing CMI for feature {feat}")
            cmi, new_dict = compute_cmi(df=df, feature=feat, target=params.target, cond=cond, num_bins=params.num_bins, ref_dict=mi_dict)
            mi_dict.update(new_dict)
            if cmi > highest_cmi:
                highest_cmi = cmi
                best_feat = feat
        assert best_feat is not None, "No candidate feature found."

        if len(qualified_features) < params.selection_budget:
            # Select the greatest feature.
            qualified_features.append(best_feat)
            top_m_cmis.append(highest_cmi)
            cand_features.remove(best_feat)
            logger.info(f"Picked candidate feature: {best_feat}, CMI: {highest_cmi}")

            # Compute the average CMI of the top m features.
            if len(top_m_cmis) == params.selection_budget:
                top_m_avg_cmi = np.mean(top_m_cmis)
            continue
        
        # When the selection budget is reached, check the return condition.
        if highest_cmi >= top_m_avg_cmi / params.prefiltering_epsilon or \
            len(qualified_features) < params.rf_suggestion_budget + 2 or \
                len(qualified_features) < params.llm_suggestion_budget + 2:
            qualified_features.append(best_feat)
            cand_features.remove(best_feat)
            logger.info(f"Selected candidate feature: {best_feat}, CMI: {highest_cmi}")
        else:
            logger.info(
                f"Highest_cmi: {highest_cmi}. AVG: {top_m_avg_cmi}."
                f"Prefiltering terminated with qualified features: {str(qualified_features)}"
            )
            break


    # Save the qualified features.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_prefiltering_file, "w", encoding="utf-8") as f:
        json.dump(qualified_features, f)
    logger.info(f"Saved qualified attributes to {params.gen_prefiltering_file}")


    return qualified_features