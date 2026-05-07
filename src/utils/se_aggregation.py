#!/usr/bin/env python3

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class AggregationOperatorRegistry:
    """
    Registry for aggregation operators with flexible selection.

    Available operators:
    - Universal: freq, is_missing, row_null_count
    - Unary: log1p, sqrt, sqrt_abs, residual, sigmoid, abs
    - Binary: add, sub, mul, div, min, max
    - Row-wise: row_sum, row_mean, row_std
    - Group-by: grp_rank, grp_mean, grp_std, grp_max, grp_min, grp_nunique

    Usage:
        # Use all operators
        ops = AggregationOperatorRegistry.enumerate_operators(...)

        # Use specific operators
        ops = AggregationOperatorRegistry.enumerate_operators(..., ops=["add", "mul", "freq"])

        # Use category shortcuts
        ops = AggregationOperatorRegistry.enumerate_operators(..., ops=["all"])
        ops = AggregationOperatorRegistry.enumerate_operators(..., ops=["unary", "binary"])
    """

    # Operator type definitions
    UNIVERSAL_OPS = ["freq", "is_missing", "row_null_count"]
    UNARY_OPS = ["log1p", "sqrt", "sqrt_abs", "residual", "sigmoid", "abs"]
    BINARY_OPS = ["add", "sub", "mul", "div", "min", "max"]
    ROW_WISE_OPS = ["row_sum", "row_mean", "row_std"]
    GROUP_BY_OPS = ["grp_rank", "grp_mean", "grp_std", "grp_max", "grp_min", "grp_nunique"]
    CATEGORY_SHORTCUTS = {
        "universal": UNIVERSAL_OPS,
        "unary": UNARY_OPS,
        "binary": BINARY_OPS,
        "row_wise": ROW_WISE_OPS,
        "group_by": GROUP_BY_OPS,
        "all": UNIVERSAL_OPS + UNARY_OPS + BINARY_OPS + ROW_WISE_OPS + GROUP_BY_OPS,
    }
    ALL_OPS = CATEGORY_SHORTCUTS["all"]

    @staticmethod
    def _freq(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_freq_{col}",
            "lambda": f"lambda df: df['{col}'].map(df['{col}'].value_counts())"
        }

    @staticmethod
    def _is_missing(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_ismissing_{col}",
            "lambda": f"lambda df: df['{col}'].isna().astype(int)"
        }

    @staticmethod
    def _row_null_count(cols: list, counter: int) -> dict:
        cols_str = str(cols)
        return {
            "name": f"agg_{counter}_row_null_count",
            "lambda": f"lambda df: df[{cols_str}].isna().sum(axis=1)"
        }

    @staticmethod
    def _log1p(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_log1p_{col}",
            "lambda": f"lambda df: pd.Series(np.log1p(df['{col}']), index=df.index)"
        }

    @staticmethod
    def _sqrt(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_sqrt_{col}",
            "lambda": f"lambda df: pd.Series(np.sqrt(df['{col}'].clip(lower=0)), index=df.index)"
        }

    @staticmethod
    def _sqrt_abs(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_sqrt_abs_{col}",
            "lambda": f"lambda df: pd.Series(np.sqrt(np.abs(df['{col}'])), index=df.index)"
        }

    @staticmethod
    def _residual(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_residual_{col}",
            "lambda": f"lambda df: df['{col}'] - np.floor(df['{col}'])"
        }

    @staticmethod
    def _sigmoid(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_sigmoid_{col}",
            "lambda": f"lambda df: pd.Series(1 / (1 + np.exp(-df['{col}'])), index=df.index)"
        }

    @staticmethod
    def _abs(col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_abs_{col}",
            "lambda": f"lambda df: pd.Series(np.abs(df['{col}']), index=df.index)"
        }

    @staticmethod
    def _add(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_add_{col1}_{col2}",
            "lambda": f"lambda df: df['{col1}'] + df['{col2}']"
        }

    @staticmethod
    def _sub(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_sub_{col1}_{col2}",
            "lambda": f"lambda df: df['{col1}'] - df['{col2}']"
        }

    @staticmethod
    def _mul(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_mul_{col1}_{col2}",
            "lambda": f"lambda df: df['{col1}'] * df['{col2}']"
        }

    @staticmethod
    def _div(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_div_{col1}_{col2}",
            "lambda": f"lambda df: df['{col1}'] / df['{col2}'].replace(0, np.nan)"
        }

    @staticmethod
    def _min(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_min_{col1}_{col2}",
            "lambda": f"lambda df: pd.Series(np.minimum(df['{col1}'], df['{col2}']), index=df.index)"
        }

    @staticmethod
    def _max(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_max_{col1}_{col2}",
            "lambda": f"lambda df: pd.Series(np.maximum(df['{col1}'], df['{col2}']), index=df.index)"
        }

    @staticmethod
    def _row_sum(cols: list, counter: int) -> dict:
        cols_str = str(cols)
        return {
            "name": f"agg_{counter}_row_sum",
            "lambda": f"lambda df: df[{cols_str}].sum(axis=1)"
        }

    @staticmethod
    def _row_mean(cols: list, counter: int) -> dict:
        cols_str = str(cols)
        return {
            "name": f"agg_{counter}_row_mean",
            "lambda": f"lambda df: df[{cols_str}].mean(axis=1)"
        }

    @staticmethod
    def _row_std(cols: list, counter: int) -> dict:
        cols_str = str(cols)
        return {
            "name": f"agg_{counter}_row_std",
            "lambda": f"lambda df: df[{cols_str}].std(axis=1)"
        }

    @staticmethod
    def _grp_rank(num_col: str, cat_col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_grp_rank_{num_col}_by_{cat_col}",
            "lambda": f"lambda df: df.groupby('{cat_col}')['{num_col}'].rank()"
        }

    @staticmethod
    def _grp_mean(num_col: str, cat_col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_grp_mean_{num_col}_by_{cat_col}",
            "lambda": f"lambda df: df.groupby('{cat_col}')['{num_col}'].transform('mean')"
        }

    @staticmethod
    def _grp_std(num_col: str, cat_col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_grp_std_{num_col}_by_{cat_col}",
            "lambda": f"lambda df: df.groupby('{cat_col}')['{num_col}'].transform('std')"
        }

    @staticmethod
    def _grp_max(num_col: str, cat_col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_grp_max_{num_col}_by_{cat_col}",
            "lambda": f"lambda df: df.groupby('{cat_col}')['{num_col}'].transform('max')"
        }

    @staticmethod
    def _grp_min(num_col: str, cat_col: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_grp_min_{num_col}_by_{cat_col}",
            "lambda": f"lambda df: df.groupby('{cat_col}')['{num_col}'].transform('min')"
        }

    @staticmethod
    def _grp_nunique(col1: str, col2: str, counter: int) -> dict:
        return {
            "name": f"agg_{counter}_grp_nunique_{col1}_by_{col2}",
            "lambda": f"lambda df: df.groupby('{col2}')['{col1}'].transform('nunique')"
        }

    @classmethod
    def _resolve_ops(cls, ops: list | str | None) -> list:
        """
        Resolve operator list from various input formats.

        Args:
            ops: None, "all", category name, or list of operator names

        Returns:
            List of operator names to use
        """
        if ops is None or ops == "all":
            return cls.ALL_OPS

        if isinstance(ops, str):
            if ops in cls.CATEGORY_SHORTCUTS:
                return cls.CATEGORY_SHORTCUTS[ops]
            return [ops]

        result = []
        for op in ops:
            if isinstance(op, str):
                if op in cls.CATEGORY_SHORTCUTS:
                    result.extend(cls.CATEGORY_SHORTCUTS[op])
                elif op in cls.ALL_OPS:
                    result.append(op)
                else:
                    logger.warning(f"Unknown operator '{op}', skipping.")
        return result

    @classmethod
    def enumerate_operators(cls,
                            numeric_cols: list,
                            categorical_cols: list,
                            all_cols: list,
                            target_col: str,
                            ops: list | str | None = None,
                            max_binary_pairs: int = 6,
                            max_groupby_pairs: int = 6) -> list:
        """
        Enumerate aggregation operators based on column types.

        Args:
            numeric_cols: List of numeric column names
            categorical_cols: List of categorical column names
            all_cols: List of all columns (for row-wise operations)
            target_col: Target column name (will be excluded)
            ops: Operators to use. Options:
                - None or "all": Use all operators
                - Category name: "universal", "unary", "binary", "row_wise", "group_by"
                - List of operator names: ["add", "mul", "freq", "sqrt"]
                - Mixed: ["unary", "add", "mul"]
            max_binary_pairs: Maximum number of binary operation pairs to generate
            max_groupby_pairs: Maximum number of group-by pairs to generate

        Returns:
            List of dicts with 'name' and 'lambda' keys
        """
        enabled_ops = cls._resolve_ops(ops)
        specs = []
        counter = 0

        # ========== Universal operators ==========
        for op_name in cls.UNIVERSAL_OPS:
            if op_name not in enabled_ops:
                continue

            if op_name == "freq":
                for col in categorical_cols:
                    if col == target_col:
                        continue
                    counter += 1
                    specs.append(cls._freq(col, counter))

            elif op_name == "is_missing":
                for col in all_cols:
                    if col == target_col:
                        continue
                    counter += 1
                    specs.append(cls._is_missing(col, counter))

            elif op_name == "row_null_count":
                counter += 1
                specs.append(cls._row_null_count(all_cols, counter))

        # ========== Unary operators ==========
        for op_name in cls.UNARY_OPS:
            if op_name not in enabled_ops:
                continue

            method = getattr(cls, f"_{op_name}")
            for col in numeric_cols:
                counter += 1
                specs.append(method(col, counter))

        # ========== Binary operators ==========
        for op_name in cls.BINARY_OPS:
            if op_name not in enabled_ops:
                continue

            if len(numeric_cols) >= 2:
                binary_count = 0
                method = getattr(cls, f"_{op_name}")
                for i, col1 in enumerate(numeric_cols):
                    if binary_count >= max_binary_pairs:
                        break
                    for col2 in numeric_cols[i+1:]:
                        if binary_count >= max_binary_pairs:
                            break
                        counter += 1
                        specs.append(method(col1, col2, counter))
                        binary_count += 1

        # ========== Row-wise operators ==========
        for op_name in cls.ROW_WISE_OPS:
            if op_name not in enabled_ops:
                continue

            if len(numeric_cols) >= 2:
                method = getattr(cls, f"_{op_name}")
                counter += 1
                specs.append(method(numeric_cols, counter))

        # ========== Group-by operators ==========
        for op_name in cls.GROUP_BY_OPS:
            if op_name not in enabled_ops:
                continue

            if op_name == "grp_nunique":
                if len(categorical_cols) >= 2:
                    for i, col1 in enumerate(categorical_cols[:2]):
                        for col2 in categorical_cols[i+1:]:
                            counter += 1
                            specs.append(cls._grp_nunique(col1, col2, counter))
            else:
                if len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
                    groupby_count = 0
                    method = getattr(cls, f"_{op_name}")
                    for cat_col in categorical_cols:
                        if groupby_count >= max_groupby_pairs:
                            break
                        for num_col in numeric_cols:
                            if groupby_count >= max_groupby_pairs:
                                break
                            counter += 1
                            specs.append(method(num_col, cat_col, counter))
                            groupby_count += 1

        return specs
