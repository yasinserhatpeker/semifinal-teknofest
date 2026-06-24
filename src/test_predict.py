"""
test_predict.py — Eğitilmiş CFTR ensemble modeliyle test verisi üzerinde tahmin.

Kullanim:
    python src/test_predict.py
    python src/test_predict.py data/raw/YARISMA_SYNTHETIC_CFTR_100BENIGN_20PATOJENIK.csv
"""
import sys, pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    roc_auc_score, f1_score,
    classification_report, confusion_matrix,
)

ROOT        = Path(__file__).parent.parent
RAW_DIR     = ROOT / "data" / "raw"
OUTPUTS_DIR = ROOT / "outputs"

DEFAULT_TEST_FILE = RAW_DIR / "YARISMA_SYNTHETIC_CFTR_100BENIGN_20PATOJENIK.csv"
MODEL_FILE        = OUTPUTS_DIR / "model_CFTR.pkl"

TARGET = "Label"


# ── Biyolojik özellik mühendisliği (train_panel.py ile aynı) ─────────────────
def _apply_bio_features(df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    from bio_features import add_bio_features
    return add_bio_features(df, raw_df)


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Test verisini modelin beklediği formata getir."""
    df = raw.copy()

    # Kimlik ve panel sütunlarını çıkar
    df = df.drop(columns=["Variant_ID", "panel"], errors="ignore")

    # CAT_ → label encoding (eksik → -1)
    for col in [c for c in df.columns if c.startswith("CAT_")]:
        df[col] = pd.Categorical(df[col]).codes

    # AA_ → one-hot
    aa_cols = [c for c in df.columns if c.startswith("AA_")]
    if aa_cols:
        df = pd.get_dummies(df, columns=aa_cols, drop_first=True)
    df[df.select_dtypes("bool").columns] = df.select_dtypes("bool").astype(int)

    # Biyolojik özellikler
    df = _apply_bio_features(df, raw)

    return df


def align_columns(df: pd.DataFrame, expected_cols: list) -> pd.DataFrame:
    """Modelin eğitildiği sütun setine hizala — eksik sütunlar 0, fazlalar atılır."""
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    return df[expected_cols]


def ensemble_predict(models: list, X: pd.DataFrame, weights: list = None) -> np.ndarray:
    probs = np.stack([m.predict_proba(X)[:, 1] for m in models], axis=1)
    if weights is not None:
        return np.dot(probs, weights)
    return probs.mean(axis=1)


def sep(title=""):
    print(f"\n{'=' * 60}")
    if title:
        print(f"  {title}")
        print("=" * 60)


# ── Ana tahmin fonksiyonu ─────────────────────────────────────────────────────
def run_prediction(test_path: Path, model_path: Path = None):
    sep(f"TEST TAHMİN  —  {test_path.name}")

    if model_path is None:
        if "PAH" in test_path.name:
            model_path = OUTPUTS_DIR / "model_PAH.pkl"
        else:
            model_path = OUTPUTS_DIR / "model_CFTR.pkl"

    # Model yükle
    if not model_path.exists():
        print(f"  [HATA] Model bulunamadı: {model_path}")
        print("  Önce ilgili modeli eğittiğinizden emin olun.")
        return

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    models     = bundle["models"]       # [CatBoost, LightGBM, XGBoost]
    threshold  = bundle["threshold"]
    feat_cols  = bundle["features"]
    weights    = bundle.get("weights", None)
    panel      = bundle.get("panel", "CFTR")

    # Test verisini yükle
    raw = pd.read_csv(test_path, low_memory=False)
    print(f"  Test boyutu : {raw.shape[0]} satır × {raw.shape[1]} sütun")

    has_label = TARGET in raw.columns
    if has_label:
        y_true = raw[TARGET].values
        print(f"  Sınıf dağılımı: Benign(0)={int((y_true==0).sum())}  Patojenik(1)={int((y_true==1).sum())}")

    # Özellik hazırlama
    if panel == "PAH":
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from train_pah import pah_features
        print("  PAH paneline özel özellik mühendisliği uygulanıyor...")
        df_feat = pah_features(raw)
    else:
        df_feat = prepare_features(raw)

    # Label sütununu çıkar
    df_feat = df_feat.drop(columns=[TARGET], errors="ignore")

    # Sütunları hizala
    df_feat = align_columns(df_feat, feat_cols)

    # Tahmin
    prob = ensemble_predict(models, df_feat, weights=weights)
    pred = (prob >= threshold).astype(int)

    # ── Sonuçlar ─────────────────────────────────────────────────────────────
    if has_label:
        try:
            auc = roc_auc_score(y_true, prob)
        except ValueError:
            auc = float("nan")
        mf1 = f1_score(y_true, pred, average="macro",  zero_division=0)
        f1n = f1_score(y_true, pred, pos_label=0,      zero_division=0)
        f1p = f1_score(y_true, pred, pos_label=1,      zero_division=0)

        print(f"\n🚀 OOF EN YÜKSEK F1-SCORE: {mf1:.4f}")
        print(f"📊 ROC-AUC SKORU: {auc:.4f}")
        print("=" * 48)

        print(f"\n🟥 SINIFLANDIRMA RAPORU:")
        print(classification_report(y_true, pred,
                                    target_names=["0 (Benign)", "1 (Patojenik)"],
                                    zero_division=0))

        cm = confusion_matrix(y_true, pred)
        tn, fp, fn, tp = cm.ravel()
        print(f"🏆 KARMAŞIKLIK MATRİSİ (CONFUSION MATRIX):")
        print(f"True Negative  (Zararsız Doğru Tahmin)       : {tn}")
        print(f"False Positive (Zararsıza Patojenik Dediğimiz): {fp}")
        print(f"False Negative (Patojeni Kaçırdığımız)       : {fn}")
        print(f"True Positive  (Patojenik Doğru Tahmin)      : {tp}")
    else:
        print("\n  (Label sütunu yok — sadece tahmin yapılıyor)")

    # ── Tahmin çıktısı ────────────────────────────────────────────────────────
    out_df = pd.DataFrame({
        "Variant_ID": raw["Variant_ID"].values if "Variant_ID" in raw.columns else range(len(raw)),
        "Prob_Patojenik": prob.round(4),
        "Tahmin": pred,
        "Tahmin_Etiketi": ["Patojenik" if p == 1 else "Benign" for p in pred],
    })
    if has_label:
        out_df["Gercek"] = y_true
        out_df["Dogru_mu"] = (pred == y_true).astype(int)

    out_path = OUTPUTS_DIR / "metrics" / f"test_predictions_{test_path.stem}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\n  Tahminler kaydedildi → {out_path}")

    sep("TAHMIN ÖZETI")
    print(f"  Toplam       : {len(pred)}")
    print(f"  Patojenik(1) : {pred.sum()}")
    print(f"  Benign(0)    : {(pred == 0).sum()}")
    print(f"  Kullanılan eşik: {threshold:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    test_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TEST_FILE
    model_file = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    
    if not test_file.exists():
        print(f"[HATA] Dosya bulunamadı: {test_file}")
        sys.exit(1)
    run_prediction(test_file, model_file)
