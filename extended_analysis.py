"""Extended multi-model benchmark, sensitivity, attribution, bias-variance, covariate-shift, applicability-domain, leave-family-out and uncertainty-calibration diagnostics for the dielectric cross-database study."""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
    BaggingRegressor, AdaBoostRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
    mean_absolute_percentage_error,
)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

PROJ = Path(__file__).resolve().parent
DATA = PROJ / "data"
OUT = PROJ / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
PARITY_DIR = OUT / "parity_all_models"
PARITY_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
GP_CAP = 1500


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_feature_cols(df):
    return [c for c in df.columns if c.startswith("MagpieData")]


def elemental_properties(feat_cols):
    props = {}
    for c in feat_cols:
        parts = c.split(" ", 2)
        prop = parts[2]
        props.setdefault(prop, []).append(c)
    return props


MODELS = {
    "XGBoost": lambda: XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                     n_jobs=8, random_state=SEED),
    "LightGBM": lambda: LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                       subsample=0.8, colsample_bytree=0.7, n_jobs=8,
                                       random_state=SEED, verbosity=-1),
    "CatBoost": lambda: CatBoostRegressor(iterations=300, depth=5, learning_rate=0.05,
                                           random_seed=SEED, verbose=False, thread_count=8),
    "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                           learning_rate=0.05, random_state=SEED),
    "RandomForest": lambda: RandomForestRegressor(n_estimators=300, n_jobs=8, random_state=SEED),
    "ExtraTrees": lambda: ExtraTreesRegressor(n_estimators=300, n_jobs=8, random_state=SEED),
    "Bagging": lambda: BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=8),
                                         n_estimators=100, n_jobs=8, random_state=SEED),
    "AdaBoost": lambda: AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=5),
                                           n_estimators=150, random_state=SEED),
    "DecisionTree": lambda: DecisionTreeRegressor(max_depth=8, random_state=SEED),
    "SVR": lambda: SVR(kernel="rbf", C=10.0, epsilon=0.01),
    "kNN": lambda: KNeighborsRegressor(n_neighbors=8, weights="distance"),
    "GaussianProcess": lambda: GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
        normalize_y=True, random_state=SEED),
    "Ridge": lambda: Ridge(alpha=1.0),
    "Lasso": lambda: Lasso(alpha=0.001, max_iter=10000),
    "ElasticNet": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
    "BayesianRidge": lambda: BayesianRidge(),
    "PLS": lambda: PLSRegression(n_components=20),
    "MLP": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                                 random_state=SEED, early_stopping=True),
    "DeepMLP": lambda: MLPRegressor(hidden_layer_sizes=(128, 64, 32), max_iter=3000,
                                     random_state=SEED, early_stopping=True, alpha=1e-3),
}
NEEDS_SCALING = {"SVR", "kNN", "Ridge", "Lasso", "ElasticNet", "BayesianRidge",
                  "PLS", "MLP", "DeepMLP", "GaussianProcess"}


def maybe_cap_gp(name, X, y, seed=SEED):
    if name == "GaussianProcess" and len(y) > GP_CAP:
        rr = np.random.RandomState(seed)
        idx = rr.choice(len(y), GP_CAP, replace=False)
        return X[idx], y[idx]
    return X, y


def extended_metrics(y_true, y_pred, y_train_mean=None, y_train_mae_naive=None):
    resid = y_pred - y_true
    out = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "mad_median_abs_error": float(np.median(np.abs(resid))),
        "mean_signed_bias": float(np.mean(resid)),
        "pearson_r": float(pearsonr(y_true, y_pred)[0]) if len(y_true) > 1 else None,
        "spearman_rho": float(spearmanr(y_true, y_pred)[0]) if len(y_true) > 1 else None,
        "kendall_tau": float(kendalltau(y_true, y_pred)[0]) if len(y_true) > 1 else None,
    }
    true_raw = np.power(10.0, y_true)
    pred_raw = np.clip(np.power(10.0, y_pred), 1e-6, None)
    out["mape_raw_pct"] = float(mean_absolute_percentage_error(true_raw, pred_raw) * 100.0)
    out["smape_raw_pct"] = float(
        np.mean(2.0 * np.abs(pred_raw - true_raw) / (np.abs(true_raw) + np.abs(pred_raw))) * 100.0
    )
    out["msle_raw"] = float(np.mean((np.log1p(pred_raw) - np.log1p(true_raw)) ** 2))
    if y_train_mae_naive is not None and y_train_mae_naive > 0:
        out["mase_log10"] = float(out["mae"] / y_train_mae_naive)
    if y_train_mean is not None:
        naive_pred = np.full_like(y_true, y_train_mean)
        out["naive_mean_mae"] = float(mean_absolute_error(y_true, naive_pred))
        out["naive_mean_r2"] = float(r2_score(y_true, naive_pred)) if len(y_true) > 1 else None
    return out


def main():
    t0 = time.time()
    mp = pd.read_parquet(DATA / "mp_dielectric_features_dedup.parquet").dropna(subset=["e_total"])
    jv = pd.read_parquet(DATA / "jarvis_dielectric_features.parquet").dropna(subset=["e_total"])
    feat_cols = get_feature_cols(mp)
    col_mean = mp[feat_cols].mean(numeric_only=True)

    def Xraw(df):
        return df[feat_cols].fillna(col_mean).to_numpy(dtype=float)

    Xmp_raw = Xraw(mp)
    ymp = np.log10(mp["e_total"].to_numpy(dtype=float))
    Xjv_raw = Xraw(jv)
    yjv = np.log10(jv["e_total"].to_numpy(dtype=float))

    scaler = StandardScaler().fit(Xmp_raw)
    Xmp_scaled = scaler.transform(Xmp_raw)
    Xjv_scaled = scaler.transform(Xjv_raw)

    Xtr_mp, Xte_mp, ytr_mp, yte_mp = train_test_split(Xmp_raw, ymp, test_size=0.2, random_state=SEED)
    Xtr_mp_s, Xte_mp_s, _, _ = train_test_split(Xmp_scaled, ymp, test_size=0.2, random_state=SEED)
    Xtr_jv, Xte_jv, ytr_jv, yte_jv = train_test_split(Xjv_raw, yjv, test_size=0.2, random_state=SEED)
    Xtr_jv_s, Xte_jv_s, _, _ = train_test_split(Xjv_scaled, yjv, test_size=0.2, random_state=SEED)

    naive_mp_mae = float(np.mean(np.abs(ytr_mp - ytr_mp.mean())))
    naive_jv_mae = float(np.mean(np.abs(ytr_jv - ytr_jv.mean())))

    log("=== Section 1-2: expanded roster, extended metrics, parity data ===")
    roster_results = {}
    timing = {}
    for name, ctor in MODELS.items():
        row = {}
        model = ctor()
        Xtr = Xtr_mp_s if name in NEEDS_SCALING else Xtr_mp
        Xte = Xte_mp_s if name in NEEDS_SCALING else Xte_mp
        Xtr_c, ytr_c = maybe_cap_gp(name, Xtr, ytr_mp)
        t1 = time.time()
        model.fit(Xtr_c, ytr_c)
        fit_time = time.time() - t1
        pred = model.predict(Xte)
        row["mp_internal"] = extended_metrics(yte_mp, pred, ytr_mp.mean(), naive_mp_mae)

        model_j = ctor()
        Xtr_j = Xtr_jv_s if name in NEEDS_SCALING else Xtr_jv
        Xte_j = Xte_jv_s if name in NEEDS_SCALING else Xte_jv
        Xtr_j_c, ytr_j_c = maybe_cap_gp(name, Xtr_j, ytr_jv)
        model_j.fit(Xtr_j_c, ytr_j_c)
        pred_j = model_j.predict(Xte_j)
        row["jarvis_internal"] = extended_metrics(yte_jv, pred_j, ytr_jv.mean(), naive_jv_mae)

        model_full_mp = ctor()
        Xtr_full = Xmp_scaled if name in NEEDS_SCALING else Xmp_raw
        Xte_full_j = Xjv_scaled if name in NEEDS_SCALING else Xjv_raw
        Xtr_full_c, ymp_c = maybe_cap_gp(name, Xtr_full, ymp)
        t2 = time.time()
        model_full_mp.fit(Xtr_full_c, ymp_c)
        timing[name] = time.time() - t2
        pred_mp2jv = model_full_mp.predict(Xte_full_j)
        row["mp_to_jarvis"] = extended_metrics(yjv, pred_mp2jv, ymp.mean(),
                                                float(np.mean(np.abs(ymp - ymp.mean()))))
        np.savetxt(PARITY_DIR / f"{name}_mp_to_jarvis.csv",
                   np.column_stack([yjv, pred_mp2jv]), delimiter=",",
                   header="true_log10,pred_log10", comments="")

        model_full_jv = ctor()
        Xtr_full_j = Xjv_scaled if name in NEEDS_SCALING else Xjv_raw
        Xte_full_mp = Xmp_scaled if name in NEEDS_SCALING else Xmp_raw
        Xtr_full_j_c, yjv_c = maybe_cap_gp(name, Xtr_full_j, yjv)
        model_full_jv.fit(Xtr_full_j_c, yjv_c)
        pred_jv2mp = model_full_jv.predict(Xte_full_mp)
        row["jarvis_to_mp"] = extended_metrics(ymp, pred_jv2mp, yjv.mean(),
                                                float(np.mean(np.abs(yjv - yjv.mean()))))

        roster_results[name] = row
        log(f"  {name}: MP-int R2={row['mp_internal']['r2']:.3f} | "
            f"MP->JV R2={row['mp_to_jarvis']['r2']:.3f} | fit_time={timing[name]:.2f}s")

    naive_rows = {
        "mp_internal": extended_metrics(yte_mp, np.full_like(yte_mp, ytr_mp.mean()), ytr_mp.mean(), naive_mp_mae),
        "jarvis_internal": extended_metrics(yte_jv, np.full_like(yte_jv, ytr_jv.mean()), ytr_jv.mean(), naive_jv_mae),
        "mp_to_jarvis": extended_metrics(yjv, np.full_like(yjv, ymp.mean()), ymp.mean(),
                                          float(np.mean(np.abs(ymp - ymp.mean())))),
        "jarvis_to_mp": extended_metrics(ymp, np.full_like(ymp, yjv.mean()), yjv.mean(),
                                          float(np.mean(np.abs(yjv - yjv.mean())))),
    }

    with open(OUT / "v5_roster_extended_metrics.json", "w") as f:
        json.dump({"models": roster_results, "naive_baseline": naive_rows,
                   "fit_time_seconds_mp_to_jarvis": timing}, f, indent=2, default=str)
    log("Section 1-2 done.")

    log("=== Section 3: grouped-permutation sensitivity ===")
    prop_groups = elemental_properties(feat_cols)
    rng = np.random.RandomState(SEED)

    def grouped_permutation_importance(model, X, y, groups, feat_cols, n_repeats=10):
        base_mae = mean_absolute_error(y, model.predict(X))
        out = {}
        for prop, cols in groups.items():
            idxs = [feat_cols.index(c) for c in cols]
            deltas = []
            for _ in range(n_repeats):
                Xp = X.copy()
                perm = rng.permutation(X.shape[0])
                Xp[:, idxs] = Xp[perm][:, idxs]
                mae_p = mean_absolute_error(y, model.predict(Xp))
                deltas.append(mae_p - base_mae)
            out[prop] = {"mean_delta_mae": float(np.mean(deltas)), "std_delta_mae": float(np.std(deltas))}
        return out

    xgb_internal = MODELS["XGBoost"]()
    xgb_internal.fit(Xtr_mp, ytr_mp)
    sens_internal = grouped_permutation_importance(xgb_internal, Xte_mp, yte_mp, prop_groups, feat_cols)

    xgb_transfer = MODELS["XGBoost"]()
    xgb_transfer.fit(Xmp_raw, ymp)
    sens_transfer = grouped_permutation_importance(xgb_transfer, Xjv_raw, yjv, prop_groups, feat_cols)

    mean_cols = [f"MagpieData mean {p}" for p in prop_groups if f"MagpieData mean {p}" in mp.columns]
    corr = mp[mean_cols].corr().to_numpy()
    high_corr_pairs = []
    for i in range(len(mean_cols)):
        for j in range(i + 1, len(mean_cols)):
            if abs(corr[i, j]) > 0.7:
                high_corr_pairs.append([mean_cols[i], mean_cols[j], float(corr[i, j])])

    with open(OUT / "v5_sensitivity_grouped_permutation.json", "w") as f:
        json.dump({
            "in_distribution_mp_internal": sens_internal,
            "cross_database_mp_to_jarvis": sens_transfer,
            "high_correlation_pairs_gt_0.7": high_corr_pairs,
            "note": "Grouped permutation importance (mean delta MAE over 10 repeats "
                    "per elemental-property group, each group = its 6 Magpie statistic "
                    "columns shuffled together). Reported as model sensitivity under "
                    "this sampling design, not as a physical causal attribution; "
                    "correlated property groups (listed above) violate the independence "
                    "assumption of a naive Sobol decomposition, which is why a grouped, "
                    "model-based permutation measure is used instead of Sobol indices.",
        }, f, indent=2, default=str)
    log("Section 3 done.")

    log("=== Section 4: SHAP attribution ===")
    import shap
    explainer = shap.TreeExplainer(xgb_transfer)
    shap_sample_idx = rng.choice(len(yjv), size=min(1000, len(yjv)), replace=False)
    shap_values = explainer.shap_values(Xjv_raw[shap_sample_idx])
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_by_feature = dict(zip(feat_cols, mean_abs_shap.tolist()))
    shap_by_property = {}
    for prop, cols in prop_groups.items():
        idxs = [feat_cols.index(c) for c in cols]
        shap_by_property[prop] = float(np.sum(mean_abs_shap[idxs]))
    np.save(OUT / "v5_shap_values_mp_to_jarvis_sample.npy", shap_values)
    with open(OUT / "v5_shap_summary.json", "w") as f:
        json.dump({
            "mean_abs_shap_by_feature": shap_by_feature,
            "mean_abs_shap_by_property_group": shap_by_property,
            "sample_size": int(len(shap_sample_idx)),
            "model": "XGBoost, trained on full MP, SHAP computed on a random 1000-compound "
                     "sample of the JARVIS-DFT test set (MP->JARVIS transfer condition).",
        }, f, indent=2, default=str)
    log("Section 4 done.")

    log("=== Section 5: bias-variance decomposition ===")
    gap_test = jv["optb88vdw_bandgap"].to_numpy(dtype=float)
    near_metal_mask = gap_test < 0.1

    def bias_variance(Xtrain, ytrain, Xtest, ytest, mask, B=40, seed=SEED):
        n = len(ytrain)
        preds = np.zeros((B, len(ytest)))
        rr = np.random.RandomState(seed)
        for b in range(B):
            idx = rr.choice(n, n, replace=True)
            m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                              n_jobs=8, random_state=seed + b)
            m.fit(Xtrain[idx], ytrain[idx])
            preds[b] = m.predict(Xtest)
        mean_pred = preds.mean(axis=0)
        bias2 = (mean_pred - ytest) ** 2
        var = preds.var(axis=0)
        out = {}
        for label, msk in [("near_metallic", mask), ("non_near_metallic", ~mask), ("all", np.ones_like(mask, dtype=bool))]:
            out[label] = {
                "n": int(msk.sum()),
                "bias2_mean": float(bias2[msk].mean()),
                "variance_mean": float(var[msk].mean()),
                "mse_mean": float((bias2[msk] + var[msk]).mean()),
            }
        return out

    bv_transfer = bias_variance(Xmp_raw, ymp, Xjv_raw, yjv, near_metal_mask, B=40)
    jv_test_idx = train_test_split(np.arange(len(yjv)), test_size=0.2, random_state=SEED)[1]
    mask_internal_test = near_metal_mask[jv_test_idx]
    bv_internal = bias_variance(Xtr_jv, ytr_jv, Xte_jv, yte_jv, mask_internal_test, B=40)

    with open(OUT / "v5_bias_variance.json", "w") as f:
        json.dump({"mp_to_jarvis_transfer": bv_transfer, "jarvis_internal": bv_internal}, f, indent=2)
    log("Section 5 done.")

    log("=== Section 6: MMD covariate shift ===")
    def rbf_mmd2(X, Y, gamma, rng_, max_n=1500):
        if len(X) > max_n:
            X = X[rng_.choice(len(X), max_n, replace=False)]
        if len(Y) > max_n:
            Y = Y[rng_.choice(len(Y), max_n, replace=False)]
        from sklearn.metrics.pairwise import rbf_kernel
        Kxx = rbf_kernel(X, X, gamma=gamma)
        Kyy = rbf_kernel(Y, Y, gamma=gamma)
        Kxy = rbf_kernel(X, Y, gamma=gamma)
        m, n = len(X), len(Y)
        return float(Kxx.sum() / (m * m) + Kyy.sum() / (n * n) - 2 * Kxy.sum() / (m * n))

    gamma = 1.0 / Xmp_scaled.shape[1]
    rng2 = np.random.RandomState(SEED)
    mmd_mp_jv = rbf_mmd2(Xmp_scaled, Xjv_scaled, gamma, rng2)
    null_vals = []
    for s in range(20):
        rr = np.random.RandomState(1000 + s)
        idx = rr.permutation(len(Xmp_scaled))
        half = len(idx) // 2
        null_vals.append(rbf_mmd2(Xmp_scaled[idx[:half]], Xmp_scaled[idx[half:]], gamma, rr))
    with open(OUT / "v5_mmd_covariate_shift.json", "w") as f:
        json.dump({
            "mmd2_mp_vs_jarvis": mmd_mp_jv,
            "null_mmd2_mp_internal_split_mean": float(np.mean(null_vals)),
            "null_mmd2_mp_internal_split_std": float(np.std(null_vals)),
            "ratio_to_null": float(mmd_mp_jv / (np.mean(null_vals) + 1e-12)),
        }, f, indent=2)
    log("Section 6 done.")

    log("=== Section 7: applicability domain ===")
    Xdom = np.vstack([Xmp_scaled, Xjv_scaled])
    ydom = np.concatenate([np.zeros(len(Xmp_scaled)), np.ones(len(Xjv_scaled))])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aucs = []
    for tr_idx, te_idx in skf.split(Xdom, ydom):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(Xdom[tr_idx], ydom[tr_idx])
        p = clf.predict_proba(Xdom[te_idx])[:, 1]
        aucs.append(roc_auc_score(ydom[te_idx], p))

    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(Xmp_scaled)
    dist_to_mp, _ = nn.kneighbors(Xjv_scaled)
    dist_to_mp = dist_to_mp.ravel()
    xgb_mp2jv_pred = MODELS["XGBoost"]()
    xgb_mp2jv_pred.fit(Xmp_raw, ymp)
    abs_err_mp2jv = np.abs(xgb_mp2jv_pred.predict(Xjv_raw) - yjv)
    ad_corr = spearmanr(dist_to_mp, abs_err_mp2jv)

    with open(OUT / "v5_applicability_domain.json", "w") as f:
        json.dump({
            "domain_classifier_auc_5fold_mean": float(np.mean(aucs)),
            "domain_classifier_auc_5fold_std": float(np.std(aucs)),
            "note_domain_auc": "AUC near 0.5 means MP and JARVIS feature distributions are "
                                "not linearly separable by a domain classifier; near 1.0 means "
                                "they are easily told apart.",
            "nn_distance_vs_abs_error_spearman_rho": float(ad_corr.statistic if hasattr(ad_corr, 'statistic') else ad_corr[0]),
            "nn_distance_vs_abs_error_spearman_p": float(ad_corr.pvalue if hasattr(ad_corr, 'pvalue') else ad_corr[1]),
            "nn_distance_mean": float(dist_to_mp.mean()),
            "nn_distance_median": float(np.median(dist_to_mp)),
        }, f, indent=2)
    log("Section 7 done.")

    log("=== Section 8: leave-one-family-out ===")
    def classify_family(formula):
        import re
        elems = set(re.findall(r"[A-Z][a-z]?", formula))
        halogens = {"F", "Cl", "Br", "I"}
        chalcogens = {"S", "Se", "Te"}
        pnictogens = {"N", "P", "As", "Sb", "Bi"}
        if "O" in elems:
            return "Oxide"
        if elems & halogens:
            return "Halide"
        if elems & chalcogens:
            return "Chalcogenide"
        if elems & pnictogens:
            return "Pnictide"
        return "Other"

    mp_fam = mp["formula_pretty"].apply(classify_family)
    fam_counts = mp_fam.value_counts().to_dict()
    lofo_results = {}
    for fam in fam_counts:
        test_mask = (mp_fam == fam).to_numpy()
        train_mask = ~test_mask
        if test_mask.sum() < 20:
            continue
        m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          n_jobs=8, random_state=SEED)
        m.fit(Xmp_raw[train_mask], ymp[train_mask])
        pred = m.predict(Xmp_raw[test_mask])
        rtr, rte = train_test_split(np.where(test_mask)[0], test_size=0.5, random_state=SEED)
        m2 = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                           n_jobs=8, random_state=SEED)
        train_idx_matched = np.concatenate([np.where(train_mask)[0], rtr])
        m2.fit(Xmp_raw[train_idx_matched], ymp[train_idx_matched])
        pred_matched = m2.predict(Xmp_raw[rte])
        lofo_results[fam] = {
            "n_test": int(test_mask.sum()),
            "n_train": int(train_mask.sum()),
            "leave_family_out_mae": float(mean_absolute_error(ymp[test_mask], pred)),
            "leave_family_out_r2": float(r2_score(ymp[test_mask], pred)) if test_mask.sum() > 1 else None,
            "matched_random_split_mae": float(mean_absolute_error(ymp[rte], pred_matched)),
            "matched_random_split_r2": float(r2_score(ymp[rte], pred_matched)) if len(rte) > 1 else None,
        }
    with open(OUT / "v5_leave_family_out.json", "w") as f:
        json.dump({"family_counts": fam_counts, "results": lofo_results}, f, indent=2)
    log("Section 8 done.")

    log("=== Section 9: UQ calibration ===")
    B_ens = 30
    rr = np.random.RandomState(SEED)
    ens_preds = np.zeros((B_ens, len(yjv)))
    n = len(ymp)
    for b in range(B_ens):
        idx = rr.choice(n, n, replace=True)
        m = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          n_jobs=8, random_state=SEED + b)
        m.fit(Xmp_raw[idx], ymp[idx])
        ens_preds[b] = m.predict(Xjv_raw)
    ens_mean = ens_preds.mean(axis=0)
    ens_std = ens_preds.std(axis=0)
    abs_err = np.abs(ens_mean - yjv)

    def coverage(mean_, std_, true_, z):
        lo, hi = mean_ - z * std_, mean_ + z * std_
        return float(np.mean((true_ >= lo) & (true_ <= hi)))

    ens_corr = spearmanr(ens_std, abs_err)
    uq_summary = {
        "ensemble": {
            "spearman_uncertainty_vs_abs_error": float(ens_corr.statistic if hasattr(ens_corr, 'statistic') else ens_corr[0]),
            "coverage_at_90pct_nominal_z1.645": coverage(ens_mean, ens_std, yjv, 1.645),
            "coverage_at_95pct_nominal_z1.96": coverage(ens_mean, ens_std, yjv, 1.96),
            "mean_predicted_std": float(ens_std.mean()),
        }
    }
    gp = MODELS["GaussianProcess"]()
    Xmp_gp, ymp_gp = maybe_cap_gp("GaussianProcess", Xmp_scaled, ymp)
    gp.fit(Xmp_gp, ymp_gp)
    gp_mean, gp_std = gp.predict(Xjv_scaled, return_std=True)
    gp_abs_err = np.abs(gp_mean - yjv)
    gp_corr = spearmanr(gp_std, gp_abs_err)
    uq_summary["gaussian_process"] = {
        "spearman_uncertainty_vs_abs_error": float(gp_corr.statistic if hasattr(gp_corr, 'statistic') else gp_corr[0]),
        "coverage_at_90pct_nominal_z1.645": coverage(gp_mean, gp_std, yjv, 1.645),
        "coverage_at_95pct_nominal_z1.96": coverage(gp_mean, gp_std, yjv, 1.96),
        "mean_predicted_std": float(gp_std.mean()),
    }
    uq_summary["note"] = ("Coverage is the calibration check (does the nominal interval "
                          "actually contain the true value at the stated rate); the Spearman "
                          "correlation with absolute error is a separate ranking/usefulness "
                          "check (does higher predicted uncertainty track higher error), and "
                          "the two are not interchangeable -- a method can rank well without "
                          "being calibrated, or vice versa.")
    with open(OUT / "v5_uq_calibration.json", "w") as f:
        json.dump(uq_summary, f, indent=2)
    log("Section 9 done.")

    pareto = {name: {"fit_time_s": timing[name], "r2_mp_to_jarvis": roster_results[name]["mp_to_jarvis"]["r2"]}
              for name in MODELS}
    with open(OUT / "v5_pareto_timing.json", "w") as f:
        json.dump(pareto, f, indent=2)

    log(f"ALL SECTIONS DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
