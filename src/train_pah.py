"""
train_pah.py — PAH paneline özel model.

PAH analizinden çıkan tasarım kararları:
  1. CAT_3 = CAT_4 = CAT_5 → sadece CAT_3 tutulur, diğerleri silinir
  2. CAT_1 (gnomAD kaynak) → popülasyon bazlı patojenite oranı özelliği
  3. CAT_3 (genotip) → ordinal encode (A/A > G/G > C/C > T/T)
  4. EK_7 ve EK_9 birincil sinyal, EK_2 PAH'a özgü ek sinyal
  5. EK_1/4/5/6/8 çok zayıf → modele verilmez
  6. AL_ %96+ NaN'lı 18 sütun düşürülür
  7. NaN sayacı PAH'ta zayıf → kaldırılır
  8. Proline (P) amino asit özelliği: yapısal kısıt değişimi
  9. Daha fazla veri (372) → depth=6, iterations=500 mümkün

Kullanim:
    python src/train_pah.py [n_trials]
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
from bio_features import (
    BLOSUM62, PAM250, HYDROPHOBICITY, GRANTHAM_C, GRANTHAM_V, GRANTHAM_P,
    aa_score, grantham, AA_CATEGORY, AA_SIZE,
)

ROOT          = Path(__file__).parent.parent
RAW_DIR       = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR   = ROOT / "outputs"
METRICS_DIR   = OUTPUTS_DIR / "metrics"

TARGET       = "Label"
PANEL        = "PAH"
N_FOLDS      = 5
RANDOM_STATE = 42
THRESHOLD    = 0.5533

# PAH'ta ayrışma gücü düşük EK_ sütunları — çıkarılır
EK_WEAK = {"EK_1", "EK_4", "EK_5", "EK_6", "EK_8"}

# CAT_1 → gözlemlenen patojenite oranı haritası (analizden)
CAT1_POS_RATE = {
    "gnomADg_MID": 0.00, "AFR": 0.33, "gnomADg_FIN": 0.50,
    "gnomADg_ASJ": 0.50, "gnomADe_AMR": 0.50, "gnomADg_SAS": 0.67,
    "gnomADg_AFR": 0.70, "EAS": 0.75, "gnomADg_EAS": 0.75,
    "gnomADe_AFR": 0.77, "gnomADg_REMAINING": 0.80, "gnomADe_SAS": 0.85,
    "gnomADe_EAS": 0.85, "gnomADe_NFE": 0.86, "gnomADe_REMAINING": 0.91,
    "gnomADg_NFE": 0.91, "SAS": 1.00, "gnomADg_AMR": 1.00,
    "EUR": 1.00, "gnomADe_ASJ": 1.00, "gnomADe_FIN": 1.00,
    "gnomADe_MID": 1.00, "AMR": 1.00,
}
CAT1_DEFAULT = 0.83  # MISSING için genel popülasyon ortalaması

# CAT_3 genotip → ordinal (A/A en yüksek POS, T/T en düşük)
CAT3_ORDINAL = {"A/A": 4, "G/G": 3, "C/C": 2, "T/T": 1}
CAT3_DEFAULT = 0


def sep(title=""):
    print(f"\n{'=' * 60}")
    if title:
        print(f"  {title}")
        print("=" * 60)


# ── PAH'a özgü özellik mühendisliği ──────────────────────────
def pah_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df = df.drop(columns=["Variant_ID", "panel", "CAT_4", "CAT_5", "CAT_6"],
                 errors="ignore")

    # ── 1. CAT_ encoding ─────────────────────────────────────
    # CAT_1: gnomAD popülasyon → patojenite oranı
    if "CAT_1" in df.columns:
        df["PAH_cat1_pos_rate"] = df["CAT_1"].map(CAT1_POS_RATE).fillna(CAT1_DEFAULT)
        df["PAH_cat1_is_eur"]   = df["CAT_1"].isin(["gnomADe_NFE", "gnomADg_NFE", "EUR"]).astype(int)
        df["PAH_cat1_is_afr"]   = df["CAT_1"].isin(["gnomADg_AFR", "gnomADe_AFR", "AFR"]).astype(int)
        df["PAH_cat1_missing"]  = df["CAT_1"].isnull().astype(int)
        df = df.drop(columns=["CAT_1"])

    # CAT_2: AllofUs kaynak → label encode
    if "CAT_2" in df.columns:
        df["CAT_2"] = pd.Categorical(df["CAT_2"]).codes

    # CAT_3: Genotip → ordinal
    if "CAT_3" in df.columns:
        df["PAH_genotype_ord"] = df["CAT_3"].map(CAT3_ORDINAL).fillna(CAT3_DEFAULT)
        df["PAH_genotype_AT"]  = df["CAT_3"].isin(["A/A", "T/T"]).astype(int)
        df = df.drop(columns=["CAT_3"])

    # ── 2. Zayıf EK_ sütunlarını çıkar ──────────────────────
    df = df.drop(columns=[c for c in EK_WEAK if c in df.columns])
    ek_cols = [c for c in df.columns if c.startswith("EK_")]

    # EK_ istatistikleri (sadece güçlü sütunlardan)
    if ek_cols:
        df["PAH_ek_mean"]      = df[ek_cols].mean(axis=1)
        df["PAH_ek_max"]       = df[ek_cols].max(axis=1)
        df["PAH_ek_std"]       = df[ek_cols].std(axis=1).fillna(0)
        df["PAH_ek7_x_ek9"]   = df.get("EK_7", 0) * df.get("EK_9", 0)
        for col in ek_cols:
            df[f"PAH_rank_{col}"] = df[col].rank(pct=True)

    # ── 3. AA_ amino asit özellikleri ────────────────────────
    aa1 = raw["AA_1"] if "AA_1" in raw.columns else None
    aa2 = raw["AA_2"] if "AA_2" in raw.columns else None

    if aa1 is not None and aa2 is not None:
        df["PAH_blosum62"]   = [aa_score(a, b, BLOSUM62) for a, b in zip(aa1, aa2)]
        df["PAH_pam250"]     = [aa_score(a, b, PAM250)   for a, b in zip(aa1, aa2)]
        df["PAH_hydro_diff"] = [
            HYDROPHOBICITY.get(str(a).upper(), np.nan) - HYDROPHOBICITY.get(str(b).upper(), np.nan)
            if not (pd.isna(a) or pd.isna(b)) else np.nan
            for a, b in zip(aa1, aa2)
        ]
        df["PAH_grantham"] = [
            grantham(str(a).upper(), str(b).upper())
            if not (pd.isna(a) or pd.isna(b)) else np.nan
            for a, b in zip(aa1, aa2)
        ]
        for col in ["PAH_blosum62", "PAH_pam250", "PAH_hydro_diff", "PAH_grantham"]:
            df[col] = df[col].fillna(df[col].median())

        # Amino asit kategori değişimleri
        cat1_arr = [AA_CATEGORY.get(str(a).upper(), -1) for a in aa1]
        cat2_arr = [AA_CATEGORY.get(str(b).upper(), -1) for b in aa2]
        sz1_arr  = [AA_SIZE.get(str(a).upper(), -1) for a in aa1]
        sz2_arr  = [AA_SIZE.get(str(b).upper(), -1) for b in aa2]

        df["PAH_cat_change"]    = [int(c1 != c2) for c1, c2 in zip(cat1_arr, cat2_arr)]
        df["PAH_cat_jump"]      = [abs(c1 - c2) if c1 >= 0 and c2 >= 0 else 0
                                    for c1, c2 in zip(cat1_arr, cat2_arr)]
        df["PAH_size_diff"]     = [abs(s1 - s2) if s1 >= 0 and s2 >= 0 else 0
                                    for s1, s2 in zip(sz1_arr, sz2_arr)]
        df["PAH_charge_change"] = [int((c1 in (2, 3)) != (c2 in (2, 3)))
                                    if c1 >= 0 and c2 >= 0 else 0
                                    for c1, c2 in zip(cat1_arr, cat2_arr)]

        # Proline özelliği: yapısal kısıt değişimi (PAH'ta P→X veya X→P kritik)
        df["PAH_to_proline"]   = [int(str(b).upper() == "P") for b in aa2]
        df["PAH_from_proline"] = [int(str(a).upper() == "P") for a in aa1]
        df["PAH_pro_change"]   = df["PAH_to_proline"] | df["PAH_from_proline"]

        # Aromatik → Non-aromatik değişim (F, W, Y → diğerleri)
        AROMATIC = {"F", "W", "Y", "H"}
        df["PAH_aromatic_loss"] = [
            int(str(a).upper() in AROMATIC and str(b).upper() not in AROMATIC)
            if not (pd.isna(a) or pd.isna(b)) else 0
            for a, b in zip(aa1, aa2)
        ]

        # Etkileşim: BLOSUM × EK_9 ve Grantham × EK_7
        if "EK_9" in df.columns:
            df["PAH_blosum_x_ek9"] = df["PAH_blosum62"] * df["EK_9"]
        if "EK_7" in df.columns:
            df["PAH_grant_x_ek7"]  = df["PAH_grantham"] * df["EK_7"]

        df = df.drop(columns=["AA_1", "AA_2"], errors="ignore")

    # ── 4. AL_ özellikler — %96+ NaN sütunları çıkar ─────────
    al_cols_all = [c for c in df.columns if c.startswith("AL_")]
    al_nan_rate = raw[al_cols_all].isnull().mean()
    al_cols = [c for c in al_cols_all if al_nan_rate.get(c, 1.0) < 0.96]
    al_drop = [c for c in al_cols_all if c not in al_cols]
    df = df.drop(columns=al_drop, errors="ignore")

    if al_cols:
        al_log = np.log1p(df[al_cols].fillna(0))
        df["PAH_al_mean"]     = df[al_cols].mean(axis=1)
        df["PAH_al_max"]      = df[al_cols].max(axis=1)
        df["PAH_al_std"]      = df[al_cols].std(axis=1).fillna(0)
        df["PAH_al_log_mean"] = al_log.mean(axis=1)
        df["PAH_al_log_max"]  = al_log.max(axis=1)
        df["PAH_al_zero_blk"] = (df[al_cols].fillna(0) == 0).sum(axis=1)

        block_size = 5
        blocks = [al_cols[i:i + block_size] for i in range(0, len(al_cols), block_size)]
        flag_cols = {}
        for b_idx, block in enumerate(blocks):
            blk_raw = df[block]
            blk_log = np.log1p(blk_raw.fillna(0))
            p = f"PAH_alblk{b_idx:02d}"
            flag_cols[f"{p}_mean"]     = blk_raw.mean(axis=1)
            flag_cols[f"{p}_max"]      = blk_raw.max(axis=1)
            flag_cols[f"{p}_std"]      = blk_raw.std(axis=1).fillna(0)
            flag_cols[f"{p}_log_mean"] = blk_log.mean(axis=1)
            flag_cols[f"{p}_nan_cnt"]  = blk_raw.isnull().sum(axis=1)
        df = pd.concat([df, pd.DataFrame(flag_cols, index=df.index)], axis=1)

    df[df.select_dtypes("bool").columns] = df.select_dtypes("bool").astype(int)
    return df


# ── Model kurucuları ──────────────────────────────────────────
def build_catboost(params):
    p = dict(params)
    p.update({"auto_class_weights": "Balanced", "eval_metric": "F1",
               "random_seed": RANDOM_STATE, "verbose": 0})
    return CatBoostClassifier(**p)


def build_lgbm(n):
    return LGBMClassifier(
        n_estimators=400 if n < 300 else 600,
        max_depth=5, reg_lambda=5, learning_rate=0.04,
        class_weight="balanced", random_state=RANDOM_STATE, verbose=-1,
    )


def build_xgb(n_neg, n_pos):
    return XGBClassifier(
        n_estimators=400 if (n_neg + n_pos) < 300 else 600,
        max_depth=5, reg_lambda=10, learning_rate=0.04,
        scale_pos_weight=n_neg / n_pos,
        eval_metric="logloss", random_state=RANDOM_STATE,
        verbosity=0, n_jobs=-1,
    )


def ensemble_prob(models, X, weights=None):
    probs = np.stack([m.predict_proba(X)[:, 1] for m in models], axis=1)
    if weights is not None:
        return np.dot(probs, weights)
    return probs.mean(axis=1)


# ── Ana eğitim fonksiyonu ─────────────────────────────────────
def run(n_trials: int = 30):
    sep(f"PAH PANELİ — PAH'A ÖZEL MODEL  [Optuna={n_trials}]")

    raw_all = pd.read_csv(PROCESSED_DIR / "combined_raw.csv", low_memory=False)
    raw_p   = raw_all[raw_all["panel"] == PANEL].reset_index(drop=True)

    df_feat = pah_features(raw_p)
    X = df_feat.drop(columns=[TARGET], errors="ignore")
    y = df_feat[TARGET]
    n_pos = int(y.sum()); n_neg = int((y == 0).sum())
    n_pos_rate = n_pos / len(y)

    print(f"  Satır     : {len(y)}")
    print(f"  POS(1)    : {n_pos}   NEG(0): {n_neg}   Oran: {y.mean():.3f}")
    print(f"  Özellikler: {X.shape[1]}")

    # ── Optuna ───────────────────────────────────────────────
    sep(f"OPTUNA — CatBoost Bayesian Optimizasyon ({n_trials} deneme)")
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "iterations":          trial.suggest_int("iterations", 200, 800),
            "depth":               trial.suggest_int("depth", 3, 6),
            "l2_leaf_reg":         trial.suggest_float("l2_leaf_reg", 1, 20),
            "learning_rate":       trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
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
            print(f" [{trial.number+1}✓ best={study.best_value:.4f}]", end="", flush=True)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, callbacks=[_cb])
    print()

    best_params = study.best_params
    print(f"\n  En iyi 3-fold ROC-AUC  : {study.best_value:.4f}")
    print(f"  En iyi parametreler:")
    for k, v in best_params.items():
        print(f"    {k:<24}: {v}")

    # ── 5-Fold CV Ensemble ────────────────────────────────────
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    oof_prob_cb  = np.zeros(len(y))
    oof_prob_lgb = np.zeros(len(y))
    oof_prob_xgb = np.zeros(len(y))
    
    models_cb = []

    sep(f"5-FOLD CV ENSEMBLE  [CatBoost + LightGBM + XGBoost]")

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

    # ── Optimize Ensemble Weights & Threshold ─────────────────
    sep("ENSEMBLE WEIGHTS & THRESHOLD OPTIMIZATION (OOF)")
    
    def ensemble_objective(trial):
        w_cb  = trial.suggest_float("w_cb", 0.0, 1.0)
        w_lgb = trial.suggest_float("w_lgb", 0.0, 1.0)
        w_xgb = trial.suggest_float("w_xgb", 0.0, 1.0)
        
        # Normalize weights
        total = w_cb + w_lgb + w_xgb
        if total == 0:
            return 0.0
        w_cb /= total
        w_lgb /= total
        w_xgb /= total
        
        # Combine probabilities
        prob = w_cb * oof_prob_cb + w_lgb * oof_prob_lgb + w_xgb * oof_prob_xgb
        
        # Optimize threshold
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
    print(f"  En iyi ağırlıklar:")
    print(f"    CatBoost          : {w_cb:.4f}")
    print(f"    LightGBM          : {w_lgb:.4f}")
    print(f"    XGBoost           : {w_xgb:.4f}")
    print(f"  En iyi eşik değeri  : {opt_threshold:.4f}")

    # Retrospective evaluation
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

    # ── Fold özet ────────────────────────────────────────────
    fold_df = pd.DataFrame(fold_rows).set_index("fold")
    sep("FOLD ORTALAMA +/- STD")
    print(f"\n  {'Metrik':<12}  {'Ortalama':>8}  {'Std':>7}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*7}")
    for col in fold_df.columns:
        print(f"  {col:<12}  {fold_df[col].mean():>8.4f}  {fold_df[col].std():>7.4f}")

    # ── OOF Sonuçları ─────────────────────────────────────────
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

    # ── Özellik önemi — screenshottaki format ─────────────────
    avg_imp = pd.concat(fold_importances, axis=1).mean(axis=1).sort_values(ascending=False)

    def grp_label(c):
        if c.startswith("PAH_") and "alblk" in c: return "PAH-BLOK"
        if c.startswith("PAH_"):   return "PAH"
        if c.startswith("EK_"):    return "EK"
        if "alblk" in c:          return "AL-BLOK"
        if c.startswith("AL_"):   return "AL"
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

    grp_map = {
        "PAH":     [c for c in avg_imp.index if c.startswith("PAH_") and "alblk" not in c],
        "EK":      [c for c in avg_imp.index if c.startswith("EK_")],
        "AL":      [c for c in avg_imp.index if c.startswith("AL_") and "alblk" not in c],
        "AL-BLOK": [c for c in avg_imp.index if "alblk" in c],
    }
    print(f"\n  {'Grup':<12}  {'Toplam%':>7}  Gorsel")
    print(f"  {'-'*12}  {'-'*7}  {'-'*22}")
    for label, cols in grp_map.items():
        pct = avg_imp[cols].sum() / total_imp * 100 if cols else 0.0
        bar = "#" * int(pct / 2)
        print(f"  {label:<12}  {pct:>6.1f}%  {bar}")

    # ── Final model kaydet ────────────────────────────────────
    sep("FINAL MODEL  (tum veri ile egitim)")
    final_cb  = build_catboost(best_params); final_cb.fit(X, y)
    final_lgb = build_lgbm(len(X));          final_lgb.fit(X, y)
    final_xgb = build_xgb(n_neg, n_pos);    final_xgb.fit(X, y)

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

    result = {
        "panel": PANEL, "threshold": opt_threshold,
        "weights": [w_cb, w_lgb, w_xgb],
        "oof_auc":  round(float(oof_auc), 4),
        "macro_f1": round(oof_mf1, 4),
        "mcc":      round(float(oof_mcc), 4),
        "f1_neg":   round(oof_f1n, 4),
        "f1_pos":   round(oof_f1p, 4),
        "best_params": best_params,
    }
    with open(METRICS_DIR / f"panel_{PANEL}_metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    fold_df.to_csv(METRICS_DIR / f"panel_{PANEL}_folds.csv")
    avg_imp.to_csv(METRICS_DIR / f"panel_{PANEL}_importance.csv", header=["importance"])

    print(f"  3 model egitildi (CatBoost, LightGBM, XGBoost).")
    print(f"  Model     : {model_path}")
    print(f"  Metrikler : {METRICS_DIR / f'panel_{PANEL}_metrics.json'}")

    sep(f"SONUC: {PANEL}  AUC={oof_auc:.4f}  MCC={oof_mcc:.4f}  MacroF1={oof_mf1:.4f}  Esik={opt_threshold:.4f}")


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    run(n_trials)
