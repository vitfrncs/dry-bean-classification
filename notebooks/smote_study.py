"""Estudo do efeito do SMOTE nos dados de treino do Dry Bean.

Execute da raiz do projeto:
    python notebooks/smote_study.py
"""

# CRIANDO ISSO AQUI PARA ENTENDER COMO O SMOTE FUNCIONA

from pathlib import Path
import sys

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dry_bean.data import load_dataset, remove_duplicates, split_dataset


def study_smote(X_train, y_train, scale_features):
    """Mostra contagens, estatísticas e exemplos antes/depois do SMOTE."""
    scaler = None
    if scale_features:
        scaler = StandardScaler()
        X_input = scaler.fit_transform(X_train)
    else:
        X_input = X_train

    sampler = SMOTE(random_state=42)
    X_resampled, y_resampled = sampler.fit_resample(X_input, y_train)

    if scaler is not None:
        X_resampled = scaler.inverse_transform(X_resampled)

    X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
    y_resampled = pd.Series(y_resampled, name=y_train.name)
    synthetic_count = len(X_train)
    X_synthetic = X_resampled.iloc[synthetic_count:].reset_index(drop=True)
    y_synthetic = y_resampled.iloc[synthetic_count:].reset_index(drop=True)

    mode = "com StandardScaler" if scale_features else "sem StandardScaler"
    print(f"\n{'=' * 72}\nSMOTE {mode}\n{'=' * 72}")
    print("\nAmostras por classe:")
    counts = pd.DataFrame({
        "antes": y_train.value_counts(),
        "depois": y_resampled.value_counts(),
    }).fillna(0).astype(int).sort_index()
    counts["sinteticas_adicionadas"] = counts["depois"] - counts["antes"]
    print(counts.to_string())

    print("\nEstatísticas das features (treino original vs. treino balanceado):")
    stats = pd.DataFrame({
        "media_antes": X_train.mean(),
        "media_depois": X_resampled.mean(),
        "desvio_antes": X_train.std(),
        "desvio_depois": X_resampled.std(),
    })
    print(stats.to_string(float_format=lambda value: f"{value:.4f}"))

    print("\nPrimeiras amostras sintéticas (valores nas unidades originais):")
    examples = X_synthetic.head(5).copy()
    examples.insert(0, "Class", y_synthetic.head(5))
    print(examples.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def main():
    df = remove_duplicates(load_dataset())
    X_train, _, y_train, _ = split_dataset(df)

    print(f"Dados de treino originais: {len(X_train)} amostras")
    print("O conjunto de teste não é usado nem alterado neste estudo.")

    study_smote(X_train, y_train, scale_features=False)
    study_smote(X_train, y_train, scale_features=True)


if __name__ == "__main__":
    main()
