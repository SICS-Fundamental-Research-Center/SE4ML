#!/usr/bin/env python3

import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .enricher_base import EnricherBase

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = os.path.join(PROJECT_ROOT, "data", "autofeat")
ALGORITHM = "LR"

# Authors-faithful basis (user directive 2026-10-14): the base table TDA sees is
# the repo's own central table — train side, base_schema + fk_cols only — never
# the harness wide frame (no pre-joined externals; discovery stays exercised).
# fk_cols = repo-base join keys kept for discovery; star repos' Key_0_0 is
# native here, so no relevant.csv bridging. InstaCart's keys are already in
# base_schema. Row alignment repo-base <-> main.csv verified 8/8 (2026-10-14).
AUTOFEAT_DATASETS = {
    "jannis":      {"repo": "jannis",     "base_table": "table_0_0",             "target": "class",     "fk_cols": ["Key_0_0"]},
    "miniboone":   {"repo": "miniboone",  "base_table": "table_0_0",             "target": "signal",    "fk_cols": ["Key_0_0"]},
    "bioresponse": {"repo": "bioresponse", "base_table": "table_0_0",            "target": "target",    "fk_cols": ["Key_0_0"]},
    "eyemove":     {"repo": "eyemove",    "base_table": "table_0_0",             "target": "label",     "fk_cols": ["Key_0_0"]},
    "school":      {"repo": "school",     "base_table": "base",                  "target": "class",     "fk_cols": ["DBN"]},
    "Tmall-50k":   {"repo": "Tmall-50k",  "base_table": "discretized",           "target": "label",     "fk_cols": ["user_id"]},
    "Tmall-full":  {"repo": "Tmall-full", "base_table": "discretized",           "target": "label",     "fk_cols": ["user_id"]},
    "InstaCart":   {"repo": "InstaCart",  "base_table": "order_products__train", "target": "reordered", "fk_cols": []},
}

# Prefer the R4.O4 sidecar autotda (SE4ML-patched, the variant every u3/u3b
# autofeat number was measured with) over the venv package. Must stay on
# sys.path for the whole process: autotda's joblib/loky workers re-import with
# the parent's sys.path (closing a window after import -> BrokenProcessPool).
_SIDECAR = os.path.join(PROJECT_ROOT, "revision", "_exp",
                        "R4.O4_resource_usage", "sidecar_pkgs")
if os.path.isdir(os.path.join(_SIDECAR, "autotda")) and _SIDECAR not in sys.path:
    sys.path.insert(0, _SIDECAR)

from autotda.autofeat_class import TDA  # noqa: E402
from autotda.functions.helper_functions import get_df_with_prefix  # noqa: E402


def _ensure_valentine_compat():
    # venv autotda calls valentine_match(df1, df2, m) (0.1.x signature) but the
    # installed valentine 1.0.0 expects (dfs_iterable, matcher). No-op under
    # the sidecar autotda (already shimmed there).
    import inspect

    import autotda.functions.relationship_functions as rf

    vm = rf.__dict__.get("valentine_match")
    if vm is None or "df1" in inspect.signature(vm).parameters:
        return

    def _compat(table1, table2, matcher_inst):
        res = vm((table1, table2), matcher_inst)
        return {((cp.source_table, cp.source_column),
                 (cp.target_table, cp.target_column)): sim
                for cp, sim in res.items()}

    rf.valentine_match = _compat


_ensure_valentine_compat()


def _ensure_autogluon_compat():
    # venv autotda calls predictor.get_model_names(), renamed model_names() in
    # the installed autogluon. No-op under the sidecar autotda.
    from autogluon.tabular import TabularPredictor

    if not hasattr(TabularPredictor, "get_model_names") and \
            hasattr(TabularPredictor, "model_names"):
        TabularPredictor.get_model_names = TabularPredictor.model_names


_ensure_autogluon_compat()


def clean_column_name(name):
    # same normalization the harness applies to main.csv, so base_schema names
    # match the repo base (school: "School Name" -> School_Name etc.)
    name = str(name).strip().replace(" ", "_").replace("(", "_").replace(")", "_").replace("*", "star")
    name = re.sub(r"[ /\\\"\'%:(),-]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def load_repo_base(cfg, base_schema=None):
    path = os.path.join(REPO_ROOT, cfg["repo"], cfg["base_table"] + ".csv")
    df = pd.read_csv(path)
    df.columns = [clean_column_name(c) for c in df.columns]
    if base_schema is not None:
        missing = [c for c in base_schema if c not in df.columns]
        assert not missing, f"base_schema cols absent from repo base: {missing}"
    return df


def stage_repository(base_df, cfg, scratch, log=logger.info):
    # base written under its canonical name; everything else symlinked
    # (incl. connections.csv — authors' canonical layout keeps it globbed).
    repo, fname = cfg["repo"], cfg["base_table"] + ".csv"
    src_dir, dst_dir = os.path.join(REPO_ROOT, repo), os.path.join(scratch, repo)
    os.makedirs(dst_dir, exist_ok=True)
    base_df.to_csv(os.path.join(dst_dir, fname), index=False, encoding="utf-8")
    n_linked = 0
    for f in sorted(os.listdir(src_dir)):
        if f == fname:
            continue
        link = os.path.join(dst_dir, f)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.join(src_dir, f), link)
        n_linked += 1
    base_rel = f"{repo}/{fname}"
    log(f"[autofeat] staged repo {repo}: base={base_rel} shape={base_df.shape} "
        f"symlinked={n_linked}")
    return base_rel


def tda_augment(scratch, cfg, base_rel, log=logger.info):
    prev_cwd = os.getcwd()
    os.chdir(scratch)  # contain AutogluonModels/ + relative reads
    weights = os.path.join(scratch, "weights")
    os.makedirs(weights, exist_ok=True)  # TDA os.mkdirs <weights>/<repo> w/o the parent
    try:
        tda = TDA(repository_location=scratch, weights_location=weights)
        tda.set_base_table(base_table=base_rel, target_column=cfg["target"])
        tda.set_dataset_repository(dataset_repository=[cfg["repo"]])
        t0 = time.time()
        tda.augment_dataset(algorithm=ALGORITHM, explain=False, verbose=False)
        best = tda.get_best_result()
    finally:
        os.chdir(prev_cwd)
    log(f"[autofeat] augment done {time.time() - t0:.1f}s: "
        f"internal_acc={best.accuracy:.4f} n_features={len(best.tree.features)} "
        f"n_joins={len(best.tree.joins)}")
    return best


def materialize_features(scratch, cfg, base_rel, tree, frame, log=logger.info):
    # evaluate_table:58-63 verbatim: right table deduped to one row per key via
    # groupby(key).sample(n=1, random_state=42) (deterministic in the RIGHT
    # table only -> identical dedup for train and test passes), left-merge.
    repo_dir = os.path.join(scratch, cfg["repo"])
    frame.to_csv(os.path.join(repo_dir, os.path.basename(base_rel)),
                 index=False, encoding="utf-8")
    base_df = get_df_with_prefix(scratch, base_rel, cfg["target"])
    for i in tree.joins:
        right = get_df_with_prefix(scratch, i.to_table)
        right = right.groupby(i.get_to_prefix()).sample(n=1, random_state=42)
        base_df = pd.merge(base_df, right, left_on=i.get_from_prefix(),
                           right_on=i.get_to_prefix(), how="left")
    assert len(base_df) == len(frame), \
        f"join changed row count: {len(frame)} -> {len(base_df)}"

    # features are prefixed "<repo>/<table>.csv.<col>"; base-prefixed ones are
    # existing base columns (skipped), outer ones stripped (collision safe).
    join_tables = [i.to_table for i in tree.joins]
    rename, skipped = {}, []
    used = set(frame.columns) | {cfg["target"]}
    for f in tree.features:
        if f.startswith(base_rel + "."):
            skipped.append(f)
            continue
        tab = next((t for t in join_tables if f.startswith(t + ".")), None)
        assert tab is not None, f"feature {f} matches no join table in {join_tables}"
        name = f[len(tab) + 1:]
        new = name if name not in used else f"{Path(tab).stem}__{name}"
        while new in used:
            new = "_" + new
        used.add(new)
        rename[f] = new
    feats = base_df[list(rename)].rename(columns=rename).reset_index(drop=True)
    log(f"[autofeat] materialized {len(rename)} new features "
        f"({len(skipped)} base-prefixed skipped) for frame {frame.shape}")
    return feats, rename


class EnricherAutofeat(EnricherBase):

    def enrich(self) -> None:
        cfg = AUTOFEAT_DATASETS[self.dataset]
        assert cfg["target"] == self.target, \
            f"target mismatch: cfg {cfg['target']} vs harness {self.target}"

        repo_base = load_repo_base(cfg, self.base_schema)
        assert len(repo_base) == len(self.data), \
            f"repo base not row-aligned with main.csv: {len(repo_base)} vs {len(self.data)}"

        # data_init reset_index()s the split frames -> their indices are NOT
        # original positions. Recompute the protocol rows on the shared
        # positional space (same seeds => same partition/subsample as data_init;
        # equivalence-checked). Selecting by data_hot.index here would silently
        # take the FIRST rows of repo_base (sorted by target on jannis ->
        # single-class base, autotda KeyError downstream).
        idx = np.arange(len(self.data))
        tr, te = train_test_split(idx, test_size=self.test_ratio,
                                  random_state=self.random_seed)
        if self.config.get("TRAIN_SUBSAMPLE", 1.0) < 1.0:
            tr = pd.Series(tr).sample(frac=self.config["TRAIN_SUBSAMPLE"],
                                      random_state=self.random_seed).to_numpy()
        assert len(tr) == len(self.data_hot) and len(te) == len(self.data_test), \
            "recomputed split disagrees with data_init"

        fk = [k for k in cfg["fk_cols"] if k not in self.base_schema]
        cols = list(self.base_schema) + fk
        learn = repo_base.iloc[np.sort(tr)][cols].reset_index(drop=True)
        test = repo_base.iloc[np.sort(te)][cols].reset_index(drop=True)

        cache_dir = os.path.join(self.data_home, "autofeat_cache")
        cache_hot = os.path.join(cache_dir, "train.feather")
        cache_test = os.path.join(cache_dir, "test.feather")
        if os.path.exists(cache_hot) and os.path.exists(cache_test):
            feats_hot = pd.read_feather(cache_hot)
            feats_test = pd.read_feather(cache_test)
            assert list(feats_hot.columns) == list(feats_test.columns), \
                "autofeat cache train/test feature mismatch"
            logger.info(f"[autofeat] cache hit {cache_dir}: "
                        f"{feats_hot.shape[1]} cached features")
            self.af_diagnostics = {
                "eval_basis": "authors-faithful repo base (base_schema+fk), harness macro-F1",
                "n_features_full": feats_hot.shape[1],
                "cache": "hit",
            }
        else:
            scratch = os.path.join(self.data_home, "autofeat_scratch")
            if os.path.exists(scratch):
                shutil.rmtree(scratch)  # per-run isolation (weights cache name is data-independent)
            os.makedirs(scratch)

            base_rel = stage_repository(learn, cfg, scratch)
            best = tda_augment(scratch, cfg, base_rel)

            feats_hot, rename = materialize_features(
                scratch, cfg, base_rel, best.tree, learn)
            feats_test, rename2 = materialize_features(
                scratch, cfg, base_rel, best.tree, test)
            assert list(rename) == list(rename2), "train/test feature mismatch"

            os.makedirs(cache_dir, exist_ok=True)
            feats_hot.reset_index(drop=True).to_feather(cache_hot)
            feats_test.reset_index(drop=True).to_feather(cache_test)
            logger.info(f"[autofeat] cached {feats_hot.shape[1]} features "
                        f"to {cache_dir}")
            self.af_diagnostics = {
                "eval_basis": "authors-faithful repo base (base_schema+fk), harness macro-F1",
                "internal_accuracy": best.accuracy,  # TDA-internal diagnostic, NOT protocol F1
                "n_features_full": len(rename),
                "n_joins": len(best.tree.joins),
                "cache": "generated",
            }

        assert len(feats_hot) == len(learn) and len(feats_test) == len(test), \
            f"autofeat features misaligned with split: {len(feats_hot)}/{len(learn)} train, " \
            f"{len(feats_test)}/{len(test)} test"

        feats_hot = feats_hot.iloc[:, :self.selection_budget]
        feats_test = feats_test.iloc[:, :self.selection_budget]

        self.data_hot_aug = pd.concat(
            [learn.drop(columns=fk), feats_hot.reset_index(drop=True)], axis=1)
        self.data_test_aug = pd.concat(
            [test.drop(columns=fk), feats_test.reset_index(drop=True)], axis=1)
        assert len(self.data_hot_aug) == len(self.data_hot), "train row count changed"
        assert len(self.data_test_aug) == len(self.data_test), "test row count changed"

        self.af_diagnostics["n_features"] = feats_hot.shape[1]
        self.af_diagnostics["features"] = list(feats_hot.columns)
        logger.info(f"[autofeat] enrich done: {self.af_diagnostics['n_features']} of "
                    f"{self.af_diagnostics['n_features_full']} cached features used "
                    f"(budget={self.selection_budget})")
