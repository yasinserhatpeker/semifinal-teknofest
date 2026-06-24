"""
train_robust.py — EK_ sinyaline bağımlı olmayan, kimyasal özellik ağırlıklı model.

Hard test analizinde EK_7 ve EK_9 sinyallerinin tersine döndüğü tespit edildi.
Bu script:
  1. EK_ sütunlarını tamamen dışarıda bırakır
  2. BLOSUM62 / PAM250 / Grantham / Hydrophobicity sinyallerine odaklanır
  3. AL_ blok istatistiklerini korur
  4. CatBoost + LightGBM + XGBoost ensemble + Optuna

Kullanim:
    python src/train_robust.py CFTR [n_trials]
"""
import sys, json, pickle, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, classification_report
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
from bio_features import add_bio_features

ROOT          = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR       = ROOT / "data" / "raw"
OUTPUTS_DIR   = ROOT / "outputs"
METRICS_DIR   = OUTPUTS_DIR / "metrics"

TARGET       = "Label"
N_FOLDS      = 5
RANDOM_STATE = 42
THRESHOLD    = 0.5533

PANEL_FILES = {
    "MASTER": RAW_DIR / "YARISMA_TRAIN_MASTER.csv",
    "KANSER": RAW_DIR / "YARISMA_TRAIN_KANSER.csv",
    "PAH":    RAW_DIR / "YARISMA_TRAIN_PAH.csv",
    "CFTR":   RAW_DIR / "YARISMA_TRAIN_CFTR.csv",
}


def sep(title=""):
    print(f"\n{'=' * 60}")
    if title:
        print(f"  {title}")
        print("=" * 60)


def load_features(panel: str):
    raw_all = pd.read_csv(PROCESSED_DIR / "combined_raw.csv", low_memory=False)
    raw_p   = raw_all[raw_all["panel"] == panel].reset_index(drop=True)

    df = raw_p.copy()
    df = df.drop(columns=["Variant_ID", "panel"], errors="ignore")

    # CAT_ → label encoding
    for col in [c for c in df.columns if c.startswith("CAT_")]:
        df[col] = pd.Categorical(df[col]).codes

    # AA_ → one-hot
    aa_cols = [c for c in df.columns if c.startswith("AA_")]
    if aa_cols:
        df = pd.get_dummies(df, columns=aa_cols, drop_first=True)
    df[df.select_dtypes("bool").columns] = df.select_dtypes("bool").astype(int)

    # Biyolojik özellikler
    df = add_bio_features(df, raw_p)

    # ── EK_ SÜTUNLARINI ÇIKAR ────────────────────────────────
    ek_cols = [c for c in df.columns if c.startswith("EK_") or c.startswith("BIO_ek")]
    df = df.drop(columns=ek_cols, errors="ignore")
    print(f"  Çıkarılan EK_ sütunları: {len(ek_cols)} adet")

    return df, raw_p


def build_catboost(params):
    p = dict(params)
    p.update({"auto_class_weights": "Balanced", "eval_metric": "F1",
               "random_seed": RANDOM_STATE, "verbose": 0})
    return CatBoostClassifier(**p)


def build_lgbm(n):
    return LGBMClassifier(n_estimators=300 if n < 200 else 500, max_depth=4,
                          reg_lambda=5, learning_rate=0.05,
                          class_weight="balanced", random_state=RANDOM_STATE, verbose=-1)


def build_xgb(n, pos_w):
    return XGBClassifier(n_estimators=300 if n < 200 else 500, max_depth=4,
                         reg_lambda=10, learning_rate=0.05,
                         scale_pos_weight=pos_w, eval_metric="logloss",
                         random_state=RANDOM_STATE, verbosity=0, n_jobs=-1)


def ensemble_prob(models, X):
    return np.stack([m.predict_proba(X)[:, 1] for m in models], axis=1).mean(axis=1)


def run(panel: str, n_trials: int = 20):
    sep(f"ROBUST MODEL — PANEL: {panel}  (EK_ hariç)")

    df, _ = load_features(panel)
    X = df.drop(columns=[TARGET], errors="ignore")
    y = df[TARGET]
    n_pos = int(y.sum()); n_neg = int((y == 0).sum())
    pos_w = n_neg / n_pos

    print(f"  Satır: {len(y)}  |  POS: {n_pos}  NEG: {n_neg}")
    print(f"  Özellik sayısı: {X.shape[1]}  (EK_ çıkarıldı)")

    # ── Optuna ───────────────────────────────────────────────
    sep(f"OPTUNA ({n_trials} deneme)")
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "iterations":          trial.suggest_int("iterations", 100, 500),
            "depth":               trial.suggest_int("depth", 3, 6),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1, 15),
            "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        }
        scores = []
        for tr, val in skf3.split(X, y):
            m = build_catboost(params)
            m.fit(X.iloc[tr], y.iloc[tr])
            prob = m.predict_proba(X.iloc[val])[:, 1]
            pred = (prob >= THRESHOLD).astype(int)
            scores.append(f1_score(y.iloc[val], pred, average="macro", zero_division=0))
        return np.mean(scores)

    print("  Arama devam ediyor", end="", flush=True)

    def _cb(study, trial):
        if trial.number % 5 == 4:
            print(f" [{trial.number+1}✓ best={study.best_value:.4f}]", end="", flush=True)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, callbacks=[_cb])
    print()
    best_params = study.best_params
    print(f"\n  En iyi 3-fold Macro F1: {study.best_value:.4f}")
    for k, v in best_params.items():
        print(f"    {k:<22}: {v}")

    # ── 5-Fold CV Ensemble ────────────────────────────────────
    n_splits = min(N_FOLDS, n_neg)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    all_prob = np.zeros(len(y))
    all_pred = np.zeros(len(y), dtype=int)
    fold_importances = []

    sep(f"5-FOLD CV ENSEMBLE  [esik={THRESHOLD}]")

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        cb  = build_catboost(best_params)
        lgb = build_lgbm(len(X_tr))
        xgb = build_xgb(len(X_tr), pos_w)

        cb.fit(X_tr, y_tr)
        lgb.fit(X_tr, y_tr)
        xgb.fit(X_tr, y_tr)

        prob = ensemble_prob([cb, lgb, xgb], X_te)
        pred = (prob >= THRESHOLD).astype(int)

        mf1 = f1_score(y_te, pred, average="macro", zero_division=0)
        try:    auc = roc_auc_score(y_te, prob)
        except: auc = float("nan")

        imp = pd.Series(cb.feature_importances_, index=X.columns).sort_values(ascending=False)
        fold_importances.append(imp)
        top5 = ", ".join(f"{c}({v:.1f}%)" for c, v in zip(imp.head(5).index, imp.head(5).values / imp.sum() * 100))

        print(f"  Fold {fold}  AUC={auc:.4f}  MacroF1={mf1:.4f}  Top-5: {top5}")

        all_prob[te_idx] = prob
        all_pred[te_idx] = pred

    # ── OOF Sonuçları ─────────────────────────────────────────
    try:    oof_auc = roc_auc_score(y.values, all_prob)
    except: oof_auc = float("nan")
    oof_mf1 = f1_score(y.values, all_pred, average="macro", zero_division=0)
    oof_f1n = f1_score(y.values, all_pred, pos_label=0,     zero_division=0)
    oof_f1p = f1_score(y.values, all_pred, pos_label=1,     zero_division=0)

    print(f"\n🚀 OOF EN YÜKSEK F1-SCORE: {oof_mf1:.4f}")
    print(f"📊 ROC-AUC SKORU: {oof_auc:.4f}")
    print("=" * 48)
    print(f"\n🟥 SINIFLANDIRMA RAPORU:")
    print(classification_report(y.values, all_pred,
                                target_names=["0 (Benign)", "1 (Patojenik)"],
                                zero_division=0))

    cm = confusion_matrix(y.values, all_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"🏆 KARMAŞIKLIK MATRİSİ (CONFUSION MATRIX):")
    print(f"True Negative  (Zararsız Doğru Tahmin)       : {tn}")
    print(f"False Positive (Zararsıza Patojenik Dediğimiz): {fp}")
    print(f"False Negative (Patojeni Kaçırdığımız)       : {fn}")
    print(f"True Positive  (Patojenik Doğru Tahmin)      : {tp}")

    # ── Özellik önemi ─────────────────────────────────────────
    avg_imp = pd.concat(fold_importances, axis=1).mean(axis=1).sort_values(ascending=False)
    print(f"\n🏆 EN ÇOK KATKI SAĞLAYAN İLK 15 ÖZNİTELİK:")
    top = avg_imp.head(15).reset_index()
    top.columns = ["Feature", "Importance"]
    print(top.to_string(index=True))

    # ── Model kaydet ──────────────────────────────────────────
    sep("FINAL MODEL KAYDI")
    final_cb  = build_catboost(best_params); final_cb.fit(X, y)
    final_lgb = build_lgbm(len(X));          final_lgb.fit(X, y)
    final_xgb = build_xgb(len(X), pos_w);   final_xgb.fit(X, y)

    model_path = OUTPUTS_DIR / f"model_{panel}_robust.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "models":    [final_cb, final_lgb, final_xgb],
            "threshold": THRESHOLD,
            "features":  list(X.columns),
        }, f)

    print(f"  Model: {model_path}")

    # ── Hard test üzerinde anında dene ───────────────────────
    hard_path = RAW_DIR / "YARISMA_SYNTHETIC_CFTR_HARD_100BENIGN_20PATOJENIK.csv"
    if hard_path.exists():
        sep("HARD TEST SONUÇLARI  (robust model)")
        raw_hard = pd.read_csv(hard_path, low_memory=False)
        y_hard   = raw_hard[TARGET].values

        dh = raw_hard.copy()
        dh = dh.drop(columns=["Variant_ID", "panel"], errors="ignore")
        for col in [c for c in dh.columns if c.startswith("CAT_")]:
            dh[col] = pd.Categorical(dh[col]).codes
        aa_c = [c for c in dh.columns if c.startswith("AA_")]
        if aa_c:
            dh = pd.get_dummies(dh, columns=aa_c, drop_first=True)
        dh[dh.select_dtypes("bool").columns] = dh.select_dtypes("bool").astype(int)
        dh = add_bio_features(dh, raw_hard)
        dh = dh.drop(columns=[TARGET], errors="ignore")

        for col in list(X.columns):
            if col not in dh.columns: dh[col] = 0
        dh = dh[list(X.columns)]

        hard_prob = ensemble_prob([final_cb, final_lgb, final_xgb], dh)
        hard_pred = (hard_prob >= THRESHOLD).astype(int)

        try:    h_auc = roc_auc_score(y_hard, hard_prob)
        except: h_auc = float("nan")
        h_mf1 = f1_score(y_hard, hard_pred, average="macro", zero_division=0)
        h_f1n = f1_score(y_hard, hard_pred, pos_label=0,     zero_division=0)
        h_f1p = f1_score(y_hard, hard_pred, pos_label=1,     zero_division=0)

        print(f"\n🚀 OOF EN YÜKSEK F1-SCORE: {h_mf1:.4f}")
        print(f"📊 ROC-AUC SKORU: {h_auc:.4f}")
        print("=" * 48)
        print(f"\n🟥 SINIFLANDIRMA RAPORU:")
        print(classification_report(y_hard, hard_pred,
                                    target_names=["0 (Benign)", "1 (Patojenik)"],
                                    zero_division=0))
        cm2 = confusion_matrix(y_hard, hard_pred)
        tn2, fp2, fn2, tp2 = cm2.ravel()
        print(f"🏆 KARMAŞIKLIK MATRİSİ (CONFUSION MATRIX):")
        print(f"True Negative  (Zararsız Doğru Tahmin)       : {tn2}")
        print(f"False Positive (Zararsıza Patojenik Dediğimiz): {fp2}")
        print(f"False Negative (Patojeni Kaçırdığımız)       : {fn2}")
        print(f"True Positive  (Patojenik Doğru Tahmin)      : {tp2}")

        print(f"\n  {'Metrik':<12}  {'Orijinal Model':>15}  {'Robust Model':>13}")
        print(f"  {'-'*12}  {'-'*15}  {'-'*13}")
        print(f"  {'AUC':<12}  {'0.4480':>15}  {h_auc:>13.4f}")
        print(f"  {'Macro F1':<12}  {'0.4610':>15}  {h_mf1:>13.4f}")
        print(f"  {'F1-NEG':<12}  {'0.6941':>15}  {h_f1n:>13.4f}")
        print(f"  {'F1-POS':<12}  {'0.2571':>15}  {h_f1p:>13.4f}")
        tp_label = "TP (20'den)"
        print(f"  {tp_label:<12}  {'8':>15}  {tp2:>13d}")
        print(f"  {'FN':<12}  {'12':>15}  {fn2:>13d}")
    print("=" * 60)


if __name__ == "__main__":
    panel    = sys.argv[1].upper() if len(sys.argv) > 1 else "CFTR"
    n_trials = int(sys.argv[2])    if len(sys.argv) > 2 else 20
    run(panel, n_trials)
