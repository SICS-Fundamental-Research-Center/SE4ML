#!/usr/bin/env python3

import os
import json
import pandas as pd
import numpy as np
import logging

from openfe import tree_to_formula

logger = logging.getLogger(__name__)


def extract_openfe_operators(feature_list):
    """
    Extract concrete aggregation operators from OpenFE feature objects.

    Args:
        feature_list: List of OpenFE feature objects (Node objects)

    Returns:
        List of dictionaries containing operator details
    """
    operators = []

    for i, feature in enumerate(feature_list):
        try:
            # Use OpenFE's built-in tree_to_formula function
            formula = tree_to_formula(feature)

            # Get input features using get_fnode()
            input_features = list(set(feature.get_fnode()))

            # Determine operator type
            operator_type = get_operator_type(feature)

            # Generate concrete pandas transformation
            concrete_transform = generate_concrete_transform(feature)

            operator_info = {
                'index': i,
                'formula': formula,
                'operator_type': operator_type,
                'input_features': input_features,
                'concrete_transformation': concrete_transform,
                'feature_name': getattr(feature, 'name', 'unknown')
            }

            operators.append(operator_info)

        except Exception as e:
            logger.warning(f"Failed to extract operator from feature {i}: {e}")
            # Add fallback entry
            operators.append({
                'index': i,
                'formula': str(feature),
                'operator_type': 'error',
                'input_features': [],
                'concrete_transformation': f'Error: {str(e)}',
                'feature_name': 'error'
            })

    return operators


def get_operator_type(feature):
    """Determine the type of operator from the feature node."""
    if not hasattr(feature, 'name'):
        return 'feature'

    op_name = feature.name

    # Group-by operations
    if op_name.startswith('GroupByThen'):
        return 'group_by_aggregation'

    # Binary operations
    if op_name in ['+', '-', '*', '/', 'min', 'max']:
        return 'binary_arithmetic'

    # Unary operations
    if op_name in ['abs', 'log', 'sqrt', 'square', 'sigmoid', 'round', 'residual']:
        return 'unary_transform'

    # Categorical operations
    if op_name in ['freq', 'Combine', 'CombineThenFreq']:
        return 'categorical'

    if op_name == 'GroupByThenNUnique':
        return 'categorical_numerical'

    return 'unknown'


def generate_concrete_transform(feature):
    """Generate concrete pandas transformation code from feature tree."""
    if not hasattr(feature, 'name'):
        return f"df['{str(feature)}']"

    op_name = feature.name

    # Handle different operator types
    if hasattr(feature, 'children') and feature.children:
        if len(feature.children) == 2:
            # Binary operations
            left = generate_concrete_transform(feature.children[0])
            right = generate_concrete_transform(feature.children[1])

            if op_name == '+':
                return f"({left} + {right})"
            elif op_name == '-':
                return f"({left} - {right})"
            elif op_name == '*':
                return f"({left} * {right})"
            elif op_name == '/':
                return f"({left} / {right}.replace(0, np.nan))"
            elif op_name == 'min':
                return f"np.minimum({left}, {right})"
            elif op_name == 'max':
                return f"np.maximum({left}, {right})"
            else:
                return f"({left} {op_name} {right})"

        elif len(feature.children) == 1:
            # Unary operations
            child = generate_concrete_transform(feature.children[0])

            if op_name == 'abs':
                return f"{child}.abs()"
            elif op_name == 'log':
                return f"np.log(np.abs({child}))"
            elif op_name == 'sqrt':
                return f"np.sqrt(np.abs({child}))"
            elif op_name == 'square':
                return f"np.square({child})"
            elif op_name == 'sigmoid':
                return f"1 / (1 + np.exp(-{child}))"
            elif op_name == 'round':
                return f"np.floor({child})"
            elif op_name == 'residual':
                return f"({child} - np.floor({child}))"
            elif op_name == 'freq':
                return f"{child}.map({child}.value_counts())"
            elif op_name.startswith('GroupByThen'):
                # Group-by operations
                return generate_groupby_transform(feature)
            else:
                return f"{op_name}({child})"

    # Leaf node - return column reference
    # Handle FNode objects properly
    if hasattr(feature, 'name'):
        return f"df['{feature.name}']"
    return f"df['{str(feature)}']"


def generate_groupby_transform(feature):
    """Generate groupby transformation code."""
    op_name = feature.name

    if hasattr(feature, 'children') and len(feature.children) >= 2:
        # First child is target, second is groupby column
        target_child = feature.children[0]
        groupby_child = feature.children[1]

        target_col = extract_column_name(target_child)
        groupby_col = extract_column_name(groupby_child)

        agg_func = op_name.replace('GroupByThen', '').lower()

        return f"df.groupby('{groupby_col}')['{target_col}'].transform('{agg_func}')"

    return f"df.groupby(...).transform('{op_name.replace('GroupByThen', '').lower()}')"


def extract_column_name(node):
    """Extract column name from a feature node."""
    if hasattr(node, 'name') and not hasattr(node, 'children'):
        return str(node.name)
    elif hasattr(node, 'children') and not node.children:
        return str(node)
    else:
        # For complex nodes, try to get the base feature
        try:
            fnode_list = node.get_fnode() if hasattr(node, 'get_fnode') else []
            return fnode_list[0] if fnode_list else str(node)
        except:
            return str(node)


def save_openfe_operators_to_file(operators, file_path):
    """
    Save OpenFE operators to a JSON file.

    Args:
        operators: List of operator dictionaries
        file_path: Path to save the JSON file
    """
    try:
        # Ensure directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # Save operators to JSON
        with open(file_path, "w") as f:
            json.dump(operators, f, indent=2)

        logger.info(f"Saved {len(operators)} OpenFE operators to {file_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save operators to {file_path}: {e}")
        return False


def load_openfe_operators_from_file(file_path):
    """
    Load OpenFE operators from a JSON file.

    Args:
        file_path: Path to the JSON file

    Returns:
        List of operator dictionaries, or empty list if file doesn't exist
    """
    try:
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                operators = json.load(f)
            logger.info(f"Loaded {len(operators)} OpenFE operators from {file_path}")
            return operators
        else:
            logger.warning(f"OpenFE operators file not found: {file_path}")
            return []

    except Exception as e:
        logger.error(f"Failed to load operators from {file_path}: {e}")
        return []


def get_openfe_operators_string(feature_list):
    """
    Get a formatted string listing all OpenFE operators from feature list.

    Args:
        feature_list: List of OpenFE feature objects (e.g., ofe.new_features_list[:n])

    Returns:
        String containing formatted list of all operators
    """
    if not feature_list:
        return "No OpenFE operators found in the feature list."

    # Extract operators using existing function
    operators = extract_openfe_operators(feature_list)

    if not operators:
        return "No operators could be extracted from the feature list."

    # Build formatted string
    result_lines = []
    result_lines.append(f"OpenFE Operators Summary ({len(operators)} operators)")
    result_lines.append("=" * 60)

    # Group by operator type for better organization
    operator_groups = {}
    for op in operators:
        op_type = op['operator_type']
        if op_type not in operator_groups:
            operator_groups[op_type] = []
        operator_groups[op_type].append(op)

    # Print operators grouped by type
    for op_type, ops in operator_groups.items():
        result_lines.append(f"\n{op_type.upper()} ({len(ops)} operators):")
        result_lines.append("-" * 40)

        for i, op in enumerate(ops, 1):
            result_lines.append(f"  {i}. Formula: {op['formula']}")
            result_lines.append(f"     Input: {op['input_features']}")
            result_lines.append(f"     Transform: {op['concrete_transformation']}")
            if i < len(ops):  # Add spacing between operators
                result_lines.append("")

    # Add summary statistics
    result_lines.append(f"\n{'='*60}")
    result_lines.append("OPERATOR TYPE SUMMARY:")
    for op_type, ops in operator_groups.items():
        result_lines.append(f"  {op_type}: {len(ops)}")
    result_lines.append(f"{'='*60}")

    return "\n".join(result_lines)


def print_openfe_operators(operators):
    """Print the OpenFE operators in a readable format."""
    if not operators:
        print("No OpenFE operators available.")
        return

    print(f"\n=== OpenFE Aggregation Operators ({len(operators)} total) ===")

    for i, op in enumerate(operators):
        print(f"\n{i+1}. Formula: {op['formula']}")
        print(f"   Type: {op['operator_type']}")
        print(f"   Input Features: {op['input_features']}")
        print(f"   Concrete: {op['concrete_transformation']}")

    print("=" * 60)