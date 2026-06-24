"""
train_kanser.py — Model training for the YARISMA_TRAIN_KANSER.csv dataset.

Egitim akisi:
  1. YARISMA_TRAIN_KANSER.csv verisini yukler ve CAT_ / AA_ kodlamalarini yapar.
  2. bio_features.py uzerinden gelismis biyolojik ozellikleri ekler.
  3. CatBoost hiperparametrelerini Optuna ile 3-Fold Stratified CV uzerinde optimize eder.
  4. 5-Fold Stratified CV ile CatBoost, LightGBM ve XGBoost Out-Of-Fold (OOF) tahminlerini alir.
  5. Ensemble agirliklarini ve esik degerini (threshold) OOF Macro F1 skorunu maksimum yapmak icin Optuna ile optimize eder.
  6. Metrikleri hesaplar ve tum modeli eğitip outputs/model_KANSER.pkl olarak kaydeder.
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

# Modul yollarini ekle
sys.path.insert(0, str(Path(__file__).parent))
from bio_features import add_bio_features

ROOT          = Path(__file__).parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR       = ROOT / "data" / "raw"
OUTPUTS_DIR   = ROOT / "outputs"
METRICS_DIR   = OUTPUTS_DIR / "metrics"

TARGET       = "Label"
PANEL        = "KANSER"
N_FOLDS      = 5
RANDOM_STATE = 42
TOP_N_LIVE   = 5
TOP_N_FINAL  = 20


def sep(title=""):
    print(f"\n{'=' * 60}")
    if title:
        print(f"  {title}")
        print("=" * 60)


def load_kanser_features():
    """KANSER panel verilerini yukler ve ozellikleri hazirlar."""
    raw = pd.read_csv(PROCESSED_DIR / "combined_raw.csv", low_memory=False)
    mask = raw["panel"] == PANEL
    raw_p = raw[mask].reset_index(drop=True)

    df = raw_p.copy()

    # Kimlik sutunlarini cikar
    df = df.drop(columns=["Variant_ID", "panel"], errors="ignore")

    # CAT_ → label encoding (NaN → -1)
    for col in [c for c in df.columns if c.startswith("CAT_")]:
        df[col] = pd.Categorical(df[col]).codes

    # AA_ → one-hot (NaN satirlari 0 alir)
    aa_cols = [c for c in df.columns if c.startswith("AA_")]
    if aa_cols:
        df = pd.get_dummies(df, columns=aa_cols, drop_first=True)
    df[df.select_dtypes("bool").columns] = df.select_dtypes("bool").astype(int)

    # Biyolojik ozellikleri ekle
    df = add_bio_features(df, raw_p)

    return df, raw_p


def build_catboost(params):
    p = dict(params)
    p.update({
        "auto_class_weights": "Balanced",
        "eval_metric": "F1",
        "random_seed": RANDOM_STATE,
        "verbose": 0
    })
    return CatBoostClassifier(**p)


def build_lgbm(n_samples):
    return LGBMClassifier(
        n_estimators=500,
        max_depth=5,
        reg_lambda=5,
        learning_rate=0.04,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        verbose=-1,
    )


def build_xgb(n_neg, n_pos):
    return XGBClassifier(
        n_estimators=500,
        max_depth=5,
        reg_lambda=10,
        learning_rate=0.04,
        scale_pos_weight=n_neg / n_pos,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=-1,
    )


def run_training(n_trials: int = 40):
    sep(f"KANSER PANEL MODEL EGITIMI  [Optuna trials={n_trials}]")

    df_feat, _ = load_kanser_features()
    X = df_feat.drop(columns=[TARGET], errors="ignore")
    y = df_feat[TARGET]

    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    print(f"  Satirlar   : {len(y)}")
    print(f"  Pozitif(1) : {n_pos}   Negatif(0): {n_neg}   Oran: {y.mean():.3f}")
    print(f"  Ozellikler : {X.shape[1]}")

    # ── Optuna: CatBoost Hiperparametre Arama ──────────────────────
    sep(f"OPTUNA — CatBoost Bayesian Optimizasyon")
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "iterations":          trial.suggest_int("iterations", 200, 800),
            "depth":               trial.suggest_int("depth", 3, 6),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1.0, 20.0),
            "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "subsample":           trial.suggest_float("subsample", 0.6, 1.0),
        }
        scores = []
        for tr, val in skf3.split(X, y):
            m = build_catboost(params)
            m.fit(X.iloc[tr], y.iloc[tr])
            prob = m.predict_proba(X.iloc[val])[:, 1]
            try:
                auc = roc_auc_score(y.iloc[val], prob)
            except:
                auc = 0.5
            scores.append(auc)
        return np.mean(scores)

    print("  Arama devam ediyor", end="", flush=True)

    def _cb(study, trial):
        if (trial.number + 1) % 5 == 0:
            print(f" [{trial.number+1}✓ best_auc={study.best_value:.4f}]", end="", flush=True)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, callbacks=[_cb])
    print()

    best_params = study.best_params
    print(f"\n  En iyi 3-fold ROC-AUC  : {study.best_value:.4f}")
    print(f"  En iyi parametreler:")
    for k, v in best_params.items():
        print(f"    {k:<24}: {v}")

    # ── 5-Fold CV Ensemble — OOF Tahmin Toplama ───────────────────
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    oof_prob_cb  = np.zeros(len(y))
    oof_prob_lgb = np.zeros(len(y))
    oof_prob_xgb = np.zeros(len(y))

    models_cb = []

    sep("5-FOLD CV ENSEMBLE  [OOF Tahmin Toplama]")

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        cb  = build_catboost(best_params)
        lgb = build_lgbm(len(X_tr))
        xgb = build_xgb(int((y_tr == 0).sum()), int(y_tr.sum()))

        cb.fit(X_tr, y_tr)
        lgb.fit(X_tr, y_tr)
        xgb.fit(X_tr, y_tr)

        oof_prob_cb[te_idx]  = cb.predict_proba(X_te)[:, 1]
        oof_prob_lgb[te_idx] = lgb.predict_proba(X_te)[:, 1]
        oof_prob_xgb[te_idx] = xgb.predict_proba(X_te)[:, 1]

        models_cb.append(cb)
        print(f"  Fold {fold} tamamlandi.")

    # ── Ensemble Agirliklari & Threshold Optimizasyonu ────────────
    sep("ENSEMBLE AGIRLIKLARI & ESİK OPTIMIZASYONU (OOF)")

    def ensemble_objective(trial):
        w_cb  = trial.suggest_float("w_cb", 0.0, 1.0)
        w_lgb = trial.suggest_float("w_lgb", 0.0, 1.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 1.0)

        # Agirliklari normalize et
        total = w_cb + w_lgb + w_xgb
        if total == 0:
            return 0.0
        w_cb /= total
        w_lgb /= total
        w_xgb /= total

        # Olasiliklari birlestir
        prob = w_cb * oof_prob_cb + w_lgb * oof_prob_lgb + w_xgb * oof_prob_xgb

        # Esigi optimize et
        threshold = trial.suggest_float("threshold", 0.3, 0.8)
        pred = (prob >= threshold).astype(int)

        return f1_score(y.values, pred, average="macro", zero_division=0)

    study_ens = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_ens.optimize(ensemble_objective, n_trials=150)

    w_cb  = study_ens.best_params["w_cb"]
    w_lgb = study_ens.best_params["w_lgb"]
    w_xgb = study_ens.best_params["w_xgb"]
    total_w = w_cb + w_lgb + w_xgb
    w_cb /= total_w
    w_lgb /= total_w
    w_xgb /= total_w

    opt_threshold = study_ens.best_params["threshold"]

    print(f"  En iyi OOF Macro F1 : {study_ens.best_value:.4f}")
    print(f"  En iyi agirliklar:")
    print(f"    CatBoost          : {w_cb:.4f}")
    print(f"    LightGBM          : {w_lgb:.4f}")
    print(f"    XGBoost           : {w_xgb:.4f}")
    print(f"  En iyi esik degeri  : {opt_threshold:.4f}")

    # Nihai OOF Olasilik ve Tahminleri
    all_prob = w_cb * oof_prob_cb + w_lgb * oof_prob_lgb + w_xgb * oof_prob_xgb
    all_pred = (all_prob >= opt_threshold).astype(int)

    fold_importances = []
    fold_rows = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        y_te = y.iloc[te_idx]
        prob_fold = all_prob[te_idx]
        pred_fold = all_pred[te_idx]

        mf1 = f1_score(y_te, pred_fold, average="macro", zero_division=0)
        f1n = f1_score(y_te, pred_fold, pos_label=0,     zero_division=0)
        f1p = f1_score(y_te, pred_fold, pos_label=1,     zero_division=0)
        try:    auc = roc_auc_score(y_te, prob_fold)
        except: auc = float("nan")

        cb = models_cb[fold-1]
        imp = pd.Series(cb.feature_importances_, index=X.columns).sort_values(ascending=False)
        fold_importances.append(imp)
        top5 = ", ".join(f"{c}({v:.1f}%)"
                         for c, v in zip(imp.head(5).index, imp.head(5).values / imp.sum() * 100))

        print(f"\n  ── Fold {fold} ──────────────────────────────────────")
        print(f"  AUC={auc:.4f}  MacroF1={mf1:.4f}  F1-NEG={f1n:.4f}  F1-POS={f1p:.4f}")
        print(f"  Top-5: {top5}")
        fold_rows.append({"fold": fold, "auc": auc, "macro_f1": mf1, "f1_neg": f1n, "f1_pos": f1p})

    # ── Fold Ozeti ────────────────────────────────────────────
    fold_df = pd.DataFrame(fold_rows).set_index("fold")
    sep("FOLD ORTALAMA +/- STD")
    print(f"\n  {'Metrik':<12}  {'Ortalama':>8}  {'Std':>7}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*7}")
    for col in fold_df.columns:
        print(f"  {col:<12}  {fold_df[col].mean():>8.4f}  {fold_df[col].std():>7.4f}")

    # ── OOF Nihai Sonuclari ────────────────────────────────────
    try:    oof_auc = roc_auc_score(y.values, all_prob)
    except: oof_auc = float("nan")
    oof_mf1 = f1_score(y.values, all_pred, average="macro", zero_division=0)
    oof_f1n = f1_score(y.values, all_pred, pos_label=0,     zero_division=0)
    oof_f1p = f1_score(y.values, all_pred, pos_label=1,     zero_division=0)

    cm = confusion_matrix(y.values, all_pred)
    tn, fp, fn, tp = cm.ravel()

    # MCC (Matthews Correlation Coefficient)
    mcc_denom = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    oof_mcc   = (tp*tn - fp*fn) / mcc_denom if mcc_denom > 0 else 0.0

    print(f"\n🚀 OOF EN YÜKSEK F1-SCORE: {oof_mf1:.4f}")
    print(f"📊 ROC-AUC SKORU: {oof_auc:.4f}")
    print("=" * 48)
    print(f"\n🟥 SINIFLANDIRMA RAPORU:")
    print(classification_report(y.values, all_pred,
                                target_names=["0 (Benign)", "1 (Patojenik)"],
                                zero_division=0))
    print(f"🏆 KARMAŞIKLIK MATRİSİ (CONFUSION MATRIX):")
    print(f"True Negative  (Zararsız Doğru Tahmin)       : {tn}")
    print(f"False Positive (Zararsıza Patojenik Dediğimiz): {fp}")
    print(f"False Negative (Patojeni Kaçırdığımız)       : {fn}")
    print(f"True Positive  (Patojenik Doğru Tahmin)      : {tp}")

    # ── Ozellik Onemi Tablosu ─────────────────────────────────
    avg_imp = pd.concat(fold_importances, axis=1).mean(axis=1).sort_values(ascending=False)

    def grp_label(c):
        if "alblk" in c:          return "AL-BLOK"
        if c.startswith("BIO_"):   return "BIO"
        if c.startswith("EK_"):    return "EK"
        if c.startswith("AL_"):    return "AL"
        if c.startswith("CAT_"):   return "CAT"
        if c.startswith("MISSING_"): return "MISSING"
        return "DIGER"

    sep("OZELLIK ONEMLERI - TOP 20  (CatBoost fold ortalaması)")
    top20 = avg_imp.head(20)
    total_imp = avg_imp.sum()
    print(f"\n  {'#':>3}  {'Ozellik':<26}  {'Onem%':>6}  {'Grup':<10}  Gorsel")
    print(f"  {'---'}  {'-'*26}  {'-'*6}  {'-'*10}  {'-'*24}")
    for rank, (feat, val) in enumerate(top20.items(), 1):
        pct  = val / total_imp * 100
        grp  = grp_label(feat)
        bars = "|" * max(1, int(pct / 0.5))
        print(f"  {rank:>3}  {feat:<26}  {pct:>5.1f}%  {grp:<10}  {bars}")

    # ── Final Modellerin Egitilmesi ──────────────────────────
    sep("FINAL MODEL EGITIMI  (tum veri ile)")
    final_cb  = build_catboost(best_params); final_cb.fit(X, y)
    final_lgb = build_lgbm(len(X));          final_lgb.fit(X, y)
    final_xgb = build_xgb(n_neg, n_pos);    final_xgb.fit(X, y)

    # Model kaydet
    model_path = OUTPUTS_DIR / f"model_{PANEL}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "models":      [final_cb, final_lgb, final_xgb],
            "weights":     [w_cb, w_lgb, w_xgb],
            "threshold":   opt_threshold,
            "features":    list(X.columns),
            "best_params": best_params,
            "panel":       PANEL,
        }, f)

    # Metrikleri kaydet
    result = {
        "panel": PANEL,
        "threshold": opt_threshold,
        "weights": [w_cb, w_lgb, w_xgb],
        "oof_auc":  round(float(oof_auc), 4),
        "macro_f1": round(oof_mf1, 4),
        "mcc":      round(float(oof_mcc), 4),
        "f1_neg":   round(oof_f1n, 4),
        "f1_pos":   round(oof_f1p, 4),
        "best_params": best_params,
    }
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / f"panel_{PANEL}_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    fold_df.to_csv(METRICS_DIR / f"panel_{PANEL}_folds.csv")
    avg_imp.to_csv(METRICS_DIR / f"panel_{PANEL}_importance.csv", header=["importance"])

    print(f"\n  Final modeller basariyla egitildi.")
    print(f"  Model bundle : {model_path}")
    print(f"  Metrikler    : {METRICS_DIR / f'panel_{PANEL}_metrics.json'}")
    sep(f"EGITIM TAMAMLANDI: AUC={oof_auc:.4f}  MCC={oof_mcc:.4f}  MacroF1={oof_mf1:.4f}  Esik={opt_threshold:.4f}")


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    run_training(n_trials)
