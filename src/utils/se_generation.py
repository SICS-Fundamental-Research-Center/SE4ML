#!/usr/bin/env python3

import os
import json
import pandas as pd
import numpy as np
from autogluon.tabular import TabularPredictor
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics.cluster import normalized_mutual_info_score
from scipy.stats import entropy
from . import prompts, common, SEParams
import logging
import warnings

from collections import Counter
from math import log2

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def sample_data(encoded_base_data_hot: pd.DataFrame, 
                data_hot: pd.DataFrame,
                params: SEParams) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    logger.info("Starting data sampling...")

    # Integrety checks.
    assert params.target in encoded_base_data_hot.columns, \
        f"Target {params.target} not in data columns."

    if len(encoded_base_data_hot.columns) <= 1 or not params.enable_error_based_sampling_generation or params.enable_data_rand_sampling:  
        # The case when the base schema contains only the target column.
        logger.info("Random sampling will be performed.")
        encoded_hot_base_data_sample = None
        if len(encoded_base_data_hot) > params.max_sample_size:
            encoded_hot_base_data_sample = \
                encoded_base_data_hot.sample(n=params.max_sample_size, random_state=params.random_seed)
        else:
            encoded_hot_base_data_sample = encoded_base_data_hot.copy() 
        
        hot_full_data_sample = data_hot.loc[encoded_hot_base_data_sample.index].copy()

         # Encode sampled full data.
        encoded_sampled_full_data = common.encode_categorical(hot_full_data_sample)
        encoded_sampled_full_data = common.binning(encoded_sampled_full_data, params)

        return hot_full_data_sample, encoded_hot_base_data_sample, encoded_sampled_full_data

    if not params.enable_data_sampling:
        logger.info("Data sampling is disabled. Using the entire dataset as the sample.")
        hot_full_data = data_hot.copy()
        encoded_full_data = common.encode_categorical(hot_full_data)
        encoded_full_data = common.binning(encoded_full_data, params)
        return data_hot, encoded_base_data_hot, encoded_full_data


    # Train or load the predictor.
    if os.path.exists(params.gen_sampling_ml_model_path):
        logger.info(f"Loading predictor from {params.gen_sampling_ml_model_path}")
        predictor = TabularPredictor.load(params.gen_sampling_ml_model_path)
    else:
        # Remove the PK from the current training schema.
        training_schema = encoded_base_data_hot.columns.tolist().copy()
        for k in params.pk:
            if k in training_schema:
                training_schema.remove(k)

        predictor = TabularPredictor(
            label=params.target, 
            eval_metric=params.eval_metric,
            path=params.gen_sampling_ml_model_path,
            verbosity=0).fit(
                train_data=encoded_base_data_hot[training_schema],
                hyperparameters={params.ml_model_shortname: params.ml_model_config["lite"]})


    # Compute the prediction probabilities.
    predict_prob = predictor.predict_proba(data=encoded_base_data_hot)
    
    # Preprocessing: remove 0s to avoid log(0) errors.
    predict_prob = predict_prob.replace(0, 1e-2)

    # Append the class label to the prediction probabilities.
    predict_prob["class"] = encoded_base_data_hot[params.target]

    # Compute the cross-entropy loss for each tuple.
    predict_prob["loss"] = predict_prob.apply(
        lambda row: -np.log(row[row["class"]]), axis=1)


    # Weighted softmax.
    predict_prob["loss"] *= params.gen_sampling_temperature
    predict_prob["softmax_loss"] =  np.exp(predict_prob["loss"]) / \
            np.sum(np.exp(predict_prob["loss"]))

    # Accept-reject sampling.
    np.random.seed(params.random_seed)
    random_indicators = np.random.rand(len(encoded_base_data_hot))
    random_indicators /= random_indicators.sum()
    tuple_probs = predict_prob["softmax_loss"].to_numpy()
    accept_vec = random_indicators < tuple_probs
    logger.info(tuple_probs)

    encoded_sampled_base_data = encoded_base_data_hot[accept_vec]
    sampled_full_data = data_hot[accept_vec]

    # Clip the sampled data to fit the max sample size.
    if len(encoded_sampled_base_data) > params.max_sample_size:
        encoded_sampled_base_data = encoded_sampled_base_data[:params.max_sample_size]
        sampled_full_data = sampled_full_data[:params.max_sample_size]
    sampled_full_data.reset_index(drop=True, inplace=True)
    encoded_sampled_base_data.reset_index(drop=True, inplace=True)

    # Encode sampled full data.
    encoded_sampled_full_data = common.encode_categorical(sampled_full_data)
    encoded_sampled_full_data = common.binning(sampled_full_data, params)

    return sampled_full_data, encoded_sampled_base_data, encoded_sampled_full_data


def entropy_from_counts(counts, base=2):
    total = sum(counts.values())
    if total == 0:
        return 0.0
    log_fn = log2 if base == 2 else (lambda p: np.log(p) / np.log(base))
    return -sum((count / total) * log_fn(count / total) for count in counts.values() if count > 0)


def joint_entropy(arrays, base=2):
    tuples = list(zip(*arrays))
    counts = Counter(tuples)
    return entropy_from_counts(counts, base)


def conditional_entropy_difference(Y, R, B, base=2):
    """
    Compute ΔH = H(Y | R) - H(Y | R, B)
    Equivalent to:
    ΔH = H(Y, R) + H(R, B) - H(Y, R, B) - H(R)
    """

    # Flatten to 1D
    Y = Y.flatten()
    B = B.flatten()

    if R is not None and R.shape[1] > 0:
        # R can contain multiple attributes
        R_cols = [R[:, i] for i in range(R.shape[1])]
        #
        H_YR = joint_entropy(R_cols + [Y], base)
        H_R = joint_entropy(R_cols, base)
        H_YRB = joint_entropy(R_cols + [B, Y], base)
        H_RB = joint_entropy(R_cols + [B], base)

        delta_H = H_YR + H_RB - H_YRB - H_R
    else:
        # R is empty
        H_Y = entropy_from_counts(Counter(Y), base)
        H_YB = joint_entropy([B, Y], base)
        H_B = entropy_from_counts(Counter(B), base)

        delta_H = H_Y + H_B - H_YB

    return delta_H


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
    base_feats = list(set(params.base_schema) - set([params.target]) - set(params.pk))
    ext_feats = sorted(ext_feats)
    base_feats = sorted(base_feats)

    if not params.enable_generation_phase:
        # Save the extracted features.
        if not os.path.exists(params.generation_home):
            os.makedirs(params.generation_home)
        with open(params.gen_ext_feat_file, "w", encoding="utf-8") as f:
            json.dump(ext_feats, f)

        logger.critical(f"Extracted {len(ext_feats)} external features from {len(ext_feats)} candidates.")

        return ext_feats

    extracted_features = []
    # TODO: configurable?
    num_shuffle = 100
    quantile_threshold = params.quantile_threshold
        
    target_feat_value = sampled_data[params.target].astype(int).values.reshape(-1, 1)
    # base_feat_value = np.column_stack([sampled_data[col] for col in base_feats]).reshape(-1, 1)
    base_feat_value = \
        np.column_stack([sampled_data[col].astype(int) for col in base_feats]).reshape(-1, 1) if base_feats else None

    np.random.seed(params.random_seed)
    for ext_feat in ext_feats:
        # candidate_feat_value = sampled_data[ext_feat].values.reshape(-1, 1)
        candidate_feat_value = sampled_data[ext_feat].astype(int).values.reshape(-1, 1)

        # Real conditional entropy difference
        delta_H_real = conditional_entropy_difference(target_feat_value, base_feat_value, candidate_feat_value)
        if delta_H_real <= 0:
            print(f"[Rejected] {ext_feat}: ΔH={delta_H_real:.4f} <= 0")
            continue

        # Shuffle test
        shuffle_deltas = []
        
        for i in range(num_shuffle):
            shuffled_candidate = np.random.permutation(candidate_feat_value.flatten()).reshape(-1, 1)
            delta_H_shuffle = conditional_entropy_difference(target_feat_value, base_feat_value, shuffled_candidate)
            shuffle_deltas.append(delta_H_shuffle)

        threshold = np.quantile(shuffle_deltas, quantile_threshold)
        max_delta, min_delta = max(shuffle_deltas), min(shuffle_deltas)

        keep = delta_H_real > threshold

        if keep:
            extracted_features.append(ext_feat)
            print(f"[Accepted] {ext_feat}: ΔH={delta_H_real:.4f} > threshold={threshold:.4f}")
        else:
            print(f"[Rejected] {ext_feat}: ΔH={delta_H_real:.4f} <= threshold={threshold:.4f}")
        
    # Save the extracted features.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_ext_feat_file, "w", encoding="utf-8") as f:
        json.dump(extracted_features, f)

    logger.critical(f"Extracted {len(extracted_features)} external features from {len(ext_feats)} candidates.")

    return extracted_features


def enumerate_and_rank_aggregation_operators(
        encoded_sampled_full_data: pd.DataFrame,
        base_schema: list,
        cand_features: list,
        cand_feature_budget: int,
        params: SEParams,
        estimation_model: str = "logistic_regression",
        llm_provided_ops: list | None = None,
) -> list:

    from . import se_aggregation
    from . import entropy_estimation

    # (1) Integrity check: verify base_schema and cand_features are valid columns
    data_columns = encoded_sampled_full_data.columns.tolist()
    for col in base_schema:
        if col not in data_columns:
            raise ValueError(f"Base schema column '{col}' not found in data columns")
    for col in cand_features:
        if col not in data_columns:
            raise ValueError(f"Candidate feature column '{col}' not found in data columns")

    logger.info(f"Integrity check passed: base_schema={len(base_schema)}, cand_features={len(cand_features)}")
    encoded_sampled_data = encoded_sampled_full_data[base_schema + cand_features].copy()

    # (2) Limit candidate features to top-cand_feature_budget by entropy reduction
    if len(cand_features) > cand_feature_budget:
        logger.info(f"Ranking {len(cand_features)} candidate features to select top {cand_feature_budget}")
        ranked_features = entropy_estimation.rank_features_by_entropy_reduction(
            data=encoded_sampled_data,
            base_features=base_schema,
            candidate_features=cand_features,
            target=params.target,
            random_state=params.random_seed,
            model_type=estimation_model,
        )
        top_cand_features = [feat for feat, _ in ranked_features[:cand_feature_budget]]
        logger.info(f"Top {cand_feature_budget} candidate features: {top_cand_features}")
    else:
        top_cand_features = cand_features

    # Determine numeric and categorical columns for operator enumeration
    numeric_cols = []
    categorical_cols = []
    for col in base_schema + top_cand_features:
        if col == params.target or col in params.pk:
            continue
        dtype = encoded_sampled_data[col].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    # (3) Obtain self-enumerated operators via se_aggregation.py
    logger.info("Enumerating aggregation operators")
    self_enumerated_ops = se_aggregation.AggregationOperatorRegistry.enumerate_operators(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        all_cols=base_schema + top_cand_features,
        target_col=params.target,
        ops="all",
        max_binary_pairs=6,
        max_groupby_pairs=6
    )
    logger.info(f"Generated {len(self_enumerated_ops)} self-enumerated operators")

    # (3.5) If llm_provided_ops is not None, append them to self-enumerated operators
    if llm_provided_ops is not None:
        self_enumerated_ops.extend(llm_provided_ops)
        logger.info(f"Appended {len(llm_provided_ops)} LLM-provided operators")

    if not params.enable_generation_phase:
        return self_enumerated_ops

    # (4) Rank operators by computing entropy reduction
    # Need to apply operators to data first to compute their entropy reduction
    logger.info(f"Ranking {len(self_enumerated_ops)} operators by entropy reduction")

    # Create a copy of data to apply operators
    data_for_ranking = encoded_sampled_data.copy()
    ranked_operators = []

    for i, op_spec in enumerate(self_enumerated_ops):
        try:
            # Apply the operator to get the new feature
            name = op_spec.get("name")
            lambda_str = op_spec.get("lambda")

            if not name or not lambda_str:
                continue

            # Skip if operator considers target
            if f"'{params.target}'" in lambda_str or f'"{params.target}"' in lambda_str:
                continue

            # Apply lambda function
            func = eval(lambda_str, {"np": np, "pd": pd})
            result = func(data_for_ranking)

            if isinstance(result, pd.Series):
                # Add the feature temporarily
                data_for_ranking[name] = result

                # Compute entropy reduction
                delta_h = entropy_estimation.compute_entropy_reduction(
                    data=data_for_ranking,
                    base_features=base_schema + top_cand_features,
                    new_feature=name,
                    target=params.target,
                    random_state=params.random_seed,
                    model_type=estimation_model
                )

                ranked_operators.append((op_spec, delta_h))
                logger.info(f"Operator {name}: entropy reduction = {delta_h:.4f} ({i+1}/{len(self_enumerated_ops)})")

                # Remove the temporary feature
                data_for_ranking.drop(columns=[name], inplace=True)

        except Exception as e:
            logger.warning(f"Failed to rank operator {op_spec.get('name', 'unknown')}: {e}")
            ranked_operators.append((op_spec, -float('inf')))

    # Sort by entropy reduction (descending)
    ranked_operators.sort(key=lambda x: x[1], reverse=True)

    # Return top features
    num_to_return = len(cand_features) if len(cand_features) > 0 else params.aggregation_lower_bar

    top_operators = [op_spec for op_spec, _ in ranked_operators[:num_to_return]]

    logger.info(f"Returning top {len(top_operators)} operators out of {len(ranked_operators)}")
    return top_operators


def get_aggregation_operators(sampled_data: pd.DataFrame,
                              data_schema: list,
                              params: SEParams,
                              examples: str=None) -> list:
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
    data_samples_str = sampled_data[data_schema].to_csv(index=False)
    
    # Columns that are available for aggregation.
    agg_columns = data_schema
    if params.target in agg_columns:
        agg_columns.remove(params.target)
    for col in params.pk:
        if col in agg_columns:
            agg_columns.remove(col)
    agg_column_tpyes = [f"{sampled_data[col].dtype} ({col})" for col in agg_columns]

    # Prepare the prompt for feature aggregation.
    # TODO: Test the new prompt.
    agg_prompt = prompts.PROMPTS["FEAT_AGG_3"].format(
        metadata=metadata_str,
        # meta_attrs=meta_attrs_str,
        data_samples=data_samples_str,
        target=params.target,
        min_length=params.aggregation_lower_bar,
        domain=str(agg_columns),
        data_types=str(agg_column_tpyes),
        model=params.ml_model,
        # examples=examples
    )

    # Call the LLM for attribute aggregation.
    model_name = params.llm_model if params.llm_path == "None" else params.llm_path
    resp = common.chat(prompt=agg_prompt, 
                       model=model_name, 
                       api_key=params.llm_api_key, 
                       model_base_url=params.llm_base_url,
                       seed=params.random_seed,
                       response_class="agg_ops")
                       
    resp_content = resp.choices[0].message.content

    agg_ops = common.extract_json_list(resp_content)

    # Write the aggregation operations to a file.
    if not os.path.exists(params.generation_home):
        os.makedirs(params.generation_home)
    with open(params.gen_agg_ops_file, "w", encoding="utf-8") as f:
        json.dump(agg_ops, f, indent=4)

    return agg_ops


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
            if f"\'{params.target}\'" in lambda_str or f"\"{params.target}\"" in lambda_str: 
                logger.warning(f"Skipping feature '{name}' that considers target.")
                continue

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
    
    logger.critical(f"Aggregated {len(new_features)} features from {len(data_schema)}.")

    if len(new_features) == 0:
        return result_df, new_features

    result_df[new_features] = common.fillna(result_df[new_features])
    # result_df[new_features] = common.binning(result_df[new_features], params)
    # result_df[new_features] = common.encode_categorical(result_df[new_features])
    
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
    
    X, Y = df[feature], df[target]
    assert not X.isna().any(), f"Feature {feature} contains NA values"
    assert not Y.isna().any(), f"Target {target} contains NA values"

    try:
        if is_discrete(X) and is_discrete(Y):
            # TODO: 1
            mi = mutual_info_score(X, Y) / np.log(2)
        elif is_discrete(Y):
            num_unique = pd.Series(Y).nunique()
            if num_unique > 0.5 * len(Y):
                # TODO
                # mi = mutual_info_score(X, Y) / np.log(2)
                return -10000
            else:
                mi = mutual_info_classif(X.values.reshape(-1, 1), Y, discrete_features=True)[0] / np.log(2)
        elif is_discrete(X):
            num_unique = pd.Series(X).nunique()
            if num_unique > 0.5 * len(X):
                return -10000
            mi = mutual_info_regression(X.values.reshape(-1, 1), Y, discrete_features=True)[0] / np.log(2)
        else:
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


def compute_cmi(df: pd.DataFrame,
                feature: str,
                target: str,
                cond: list,
                num_bins: int,
                ref_dict: dict,
                sample_size: int = None) -> tuple[float,dict]:

    """
    CMI(feature; target | cond) :=
        MI(feature; target) -
        1/|cond| * sum_{c in cond} MI(feature; c)

    This is an approximation and can be negative.

    Args:
        df: Input DataFrame
        feature: Feature column name
        target: Target column name
        cond: List of conditioning features
        num_bins: Number of bins for discretization
        ref_dict: Reference dictionary for cached MI values
        sample_size: Maximum number of rows to sample for computation.
                    If None, use all data. Performance optimization for large datasets.
    """

    # Apply sampling if sample_size is specified and DataFrame is larger
    if sample_size is not None and len(df) > sample_size:
        df_sample = df.sample(n=sample_size, random_state=42)  # Fixed seed for reproducibility
    else:
        df_sample = df

    mi_dict = {}

    # TODO: TEST compute normalized_mutual_info_score
    if (feature, target) not in ref_dict:
        cmi = compute_normalized_mutual_info(df=df_sample, feature=feature, target=target, bins=num_bins)
        mi_dict[(feature, target)] = cmi
    else:
        cmi = ref_dict[(feature, target)]
    
    if cmi < -100:
        return cmi, mi_dict

    bias = 0
    for c in cond:
        if (feature, c) in ref_dict:
            norm_mi = ref_dict[(feature, c)]
        else:
            norm_mi = compute_normalized_mutual_info(df=df_sample, feature=feature, target=c, bins=num_bins)
            mi_dict[(feature,c)] = norm_mi
        bias += norm_mi
    # TODO: len(cond) --> 2 (if binary)
    bias = bias / len(cond) if len(cond) > 0 else bias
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

    if params.target in base_features:
        base_features.remove(params.target)

    while len(cand_features) > 0:
        # Compute the candidate with the highest CMI with the target.
        highest_cmi, best_feat = -np.inf, None
        for feat in cand_features:
            cond = base_features + qualified_features
            cmi, new_dict = compute_cmi(df=df, feature=feat, target=params.target, cond=cond, num_bins=params.num_bins, ref_dict=mi_dict, sample_size=params.cmi_sample_size)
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
        if highest_cmi >= top_m_avg_cmi / params.prefiltering_epsilon:
            qualified_features.append(best_feat)
            cand_features.remove(best_feat)
            logger.info(f"Selected candidate feature: {best_feat}, CMI: {highest_cmi}, AVG: {top_m_avg_cmi}.")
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
        qualified_features_cp = qualified_features.copy()
        qualified_features_cp.append(str(len(qualified_features)))
        json.dump(qualified_features_cp, f)
    logger.info(f"Saved qualified attributes to {params.gen_prefiltering_file}")
    logger.info(f"{len(qualified_features)} qualified features: {qualified_features}")

    return qualified_features