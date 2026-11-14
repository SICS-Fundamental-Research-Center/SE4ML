#!/usr/bin/env python3

import logging
import os
import time
import pandas as pd
from .enricher_base import EnricherBase
from autofeat import AutoFeatClassifier

logger = logging.getLogger(__name__)

class EnricherAutofeatPip(EnricherBase):
    """pip-autofeat baseline enricher (no external data), R4.O3.

    Design decisions (full census: revision/_exp/R4.O3_autofeat_nofeat_ext/results/autofeat_api.txt):
    - selection_budget is NOT mapped: autofeat 2.1.3 exposes no parameter capping the number
      of selected features (featsel_runs = robustness only). Per exp_spec ("do not force it if
      the API has no natural slot"), all autofeat-selected NEW features are kept and the count
      is logged next to selection_budget for the record.
    - autofeat's transform() returns all original columns plus its selected new features, so
      data_hot_aug/data_test_aug = transform(X) + the untouched target column: base schema
      always present, enrichment appended — same aug-frame semantics as the openfe baseline.
    - autofeat 2.1.3 pins numpy<2; installed --no-deps with numpy 2.1.3 kept (untested-by-
      upstream combination, validated by the numpy2_compat_smoke micro-fit) — re-validate at
      probe time.
    - Numeric base schemas only (no categorical_cols support); fits the K7 datasets.
    - The split from data_init() is final: frames are never re-split here.
    """

    def __init__(self, config: str) -> None:
        super().__init__(config=config)

        self.af_n_jobs = int(os.environ.get("AUTOFEAT_PIP_N_JOBS", "1"))
        self.af_featsel_runs = int(os.environ.get("AUTOFEAT_PIP_FEATSEL_RUNS", "5"))
        self.af = AutoFeatClassifier(
            feateng_steps=2,
            featsel_runs=self.af_featsel_runs,
            n_jobs=self.af_n_jobs,
            verbose=1,
        )

    def enrich(self) -> None:
        assert self.data_hot is not None, "data_hot is None. Please call data_init() first."
        assert self.data_test is not None, "data_test is None. Please call data_init() first."
        assert self.target in self.data_hot.columns, f"Target {self.target} not in data_hot columns."

        """
        Projecting to the base schema so that autofeat only sees the no-external-data
        features (same guard as the openfe baseline).
        """
        if len(self.base_schema) > 1:
            self.data_hot = self.data_hot[self.base_schema]
            self.data_test = self.data_test[self.base_schema]

        train_x = self.data_hot.drop(columns=[self.target])
        train_y = self.data_hot[self.target]
        test_x = self.data_test.drop(columns=[self.target])
        test_y = self.data_test[self.target]

        use_cache = os.environ.get("AUTOFEAT_PIP_CACHE") == "1"
        use_budget = use_cache and os.environ.get("AUTOFEAT_PIP_BUDGET") == "1"

        if (self.af_n_jobs, self.af_featsel_runs) == (1, 5):
            cache_dir = os.path.join(self.data_home, "autofeat_pip_cache")
        else:
            cache_dir = os.path.join(self.data_home, "autofeat_pip_cache",
                                     f"nj{self.af_n_jobs}_fr{self.af_featsel_runs}")
        cache_hot = os.path.join(cache_dir, "train.feather")
        cache_test = os.path.join(cache_dir, "test.feather")

        if use_cache and os.path.exists(cache_hot) and os.path.exists(cache_test):
            feats_hot = pd.read_feather(cache_hot)
            feats_test = pd.read_feather(cache_test)
            assert list(feats_hot.columns) == list(feats_test.columns), \
                "autofeat_pip cache train/test feature mismatch"
            assert len(feats_hot) == len(train_x) and len(feats_test) == len(test_x), \
                (f"autofeat_pip cache misaligned with split: {len(feats_hot)}/{len(train_x)} "
                 f"train, {len(feats_test)}/{len(test_x)} test")
            logger.info(f"AutoFeat: cache hit {cache_dir}: {feats_hot.shape[1]} cached features")
            n_full = feats_hot.shape[1]
            if use_budget and n_full > self.selection_budget:
                feats_hot = feats_hot.iloc[:, :self.selection_budget]
                feats_test = feats_test.iloc[:, :self.selection_budget]
                logger.info(f"AutoFeat: budget truncation kept first {self.selection_budget} "
                            f"of {n_full} (selection order)")
            new_features = list(feats_hot.columns)
            self.data_hot_aug = train_x.copy()
            self.data_test_aug = test_x.copy()
            self.data_hot_aug[new_features] = feats_hot.to_numpy()
            self.data_test_aug[new_features] = feats_test.to_numpy()
            self.data_hot_aug[self.target] = train_y.to_numpy()
            self.data_test_aug[self.target] = test_y.to_numpy()
            assert list(self.data_hot_aug.columns) == list(self.data_test_aug.columns), \
                "AutoFeat produced mismatched columns between data_hot_aug and data_test_aug."
            assert len(self.data_hot_aug) == len(self.data_hot), "AutoFeat changed the train row count."
            assert len(self.data_test_aug) == len(self.data_test), "AutoFeat changed the test row count."
            return

        
        from sklearn.preprocessing import LabelEncoder

        obj_cols = [c for c in train_x.columns if train_x[c].dtype == object]
        if obj_cols:
            train_x_enc, test_x_enc = train_x.copy(), test_x.copy()
            for c in obj_cols:
                le = LabelEncoder().fit(
                    pd.concat([train_x[c], test_x[c]], ignore_index=True).astype(str))
                train_x_enc[c] = le.transform(train_x[c].astype(str))
                test_x_enc[c] = le.transform(test_x[c].astype(str))
            logger.info(f"AutoFeat: label-encoded {len(obj_cols)} object base column(s) (internal only)")
        else:
            train_x_enc, test_x_enc = train_x, test_x

        logger.info(f"{'='*70}")
        logger.info(f"AutoFeat: fitting on {len(train_x)} rows x {len(train_x.columns)} base features")
        start = time.perf_counter()

        # fit_transform = fit, and directly returns the train frame with autofeat's
        # selected new features appended; the test frame is only ever transformed.
        hot_aug = self.af.fit_transform(train_x_enc, train_y)
        wall_time = time.perf_counter() - start
        test_aug = self.af.transform(test_x_enc)

        new_features = [c for c in hot_aug.columns if c not in train_x_enc.columns]
        logger.info(f"{'='*70}")
        logger.info(
            f"AutoFeat: kept {len(new_features)} new features "
            f"(selection_budget={self.selection_budget} NOT applied - autofeat selects "
            f"internally, no natural cap parameter; see module docstring)"
        )
        logger.info(f"AutoFeat: feature engineering + selection wall time: {wall_time:.2f}s")
        for i, feature in enumerate(new_features, 1):
            logger.info(f"Feature {i}: {feature}")

        if use_cache:
            # Atomic write: each frame lands via tmp+rename, and the cache only ever
            # appears complete — a failed/aborted generation must not leave a half
            # cache behind (the P3 gate retries on a clean slate).
            os.makedirs(cache_dir, exist_ok=True)
            tmp_hot, tmp_test = cache_hot + ".tmp", cache_test + ".tmp"
            hot_aug[new_features].reset_index(drop=True).to_feather(tmp_hot)
            test_aug[new_features].reset_index(drop=True).to_feather(tmp_test)
            os.replace(tmp_hot, cache_hot)
            os.replace(tmp_test, cache_test)
            logger.info(f"AutoFeat: cached {len(new_features)} kept features "
                        f"(train+test, selection order) to {cache_dir}")
        if use_budget:
            new_features = new_features[:self.selection_budget]
            logger.info(f"AutoFeat: budget truncation kept first {self.selection_budget} "
                        f"(selection order)")

        # Splice the new feature columns onto the ORIGINAL frames (row order is
        # preserved by fit_transform/transform) and re-attach the (never re-split)
        # target column; both aug frames carry identical columns since transform()
        # is column-order deterministic. The encoded-originals part of hot_aug/test_aug
        # is discarded — the base schema stays verbatim.
        self.data_hot_aug = train_x.copy()
        self.data_test_aug = test_x.copy()
        self.data_hot_aug[new_features] = hot_aug[new_features].to_numpy()
        self.data_test_aug[new_features] = test_aug[new_features].to_numpy()
        self.data_hot_aug[self.target] = train_y.to_numpy()
        self.data_test_aug[self.target] = test_y.to_numpy()

        assert list(self.data_hot_aug.columns) == list(self.data_test_aug.columns), \
            "AutoFeat produced mismatched columns between data_hot_aug and data_test_aug."
        assert len(self.data_hot_aug) == len(self.data_hot), "AutoFeat changed the train row count."
        assert len(self.data_test_aug) == len(self.data_test), "AutoFeat changed the test row count."
