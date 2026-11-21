"""Investiga quais grupos de atributos distinguem DERMASON e SIRA.

Execute na raiz do repositório:
    python notebooks/estudo_dermason_sira.py

Experimento exploratório: usa somente o conjunto de treinamento do projeto.
Não altera os modelos nem os resultados finais do trabalho.
"""

from pathlib import Path
import sys

# Permite importar src.dry_bean mesmo executando o script em notebooks/.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dry_bean.data import load_dataset, remove_duplicates, split_dataset

# Divisão exploratória dos atributos: dimensões e descritores de forma.
DIMENSOES = [
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "ConvexArea", "EquivDiameter",
]
FORMA = [
    "AspectRatio", "Eccentricity", "Extent", "Solidity", "Roundness",
    "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3",
    "ShapeFactor4",
]


def main():
    df = remove_duplicates(load_dataset())
    X_train, _, y_train, _ = split_dataset(df)

    # Usamos apenas as duas variedades, sempre nos dados de TREINO.
    mask = y_train.isin(["DERMASON", "SIRA"])
    X = X_train.loc[mask]
    y = y_train.loc[mask]
    print(f"Instâncias de treino: {len(X)} ({y.value_counts().to_dict()})")

    grupos = {
        "Todos (16)": list(X.columns),
        "Dimensões (6)": DIMENSOES,
        "Forma (10)": FORMA,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rotulos = ["DERMASON", "SIRA"]
    resultados = []

    for nome, colunas in grupos.items():
        modelo = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10))
        # Cada previsão vem de um fold em que o exemplo NÃO foi treinado.
        previsoes = cross_val_predict(modelo, X[colunas], y, cv=cv)
        matriz = confusion_matrix(y, previsoes, labels=rotulos)

        resultado = {
            "grupo": nome,
            "n_atributos": len(colunas),
            "f1_macro_cv": f1_score(y, previsoes, average="macro"),
            "acuracia_balanceada_cv": balanced_accuracy_score(y, previsoes),
            "dermason_como_sira": int(matriz[0, 1]),
            "sira_como_dermason": int(matriz[1, 0]),
            "total_erros": int(matriz[0, 1] + matriz[1, 0]),
            "recall_dermason": matriz[0, 0] / matriz[0].sum(),
            "recall_sira": matriz[1, 1] / matriz[1].sum(),
        }
        resultados.append(resultado)
        print(f"\n=== {nome} ===")
        print(f"F1-macro (previsões fora do fold): {resultado['f1_macro_cv']:.4f}")
        print(f"Erros DERMASON → SIRA: {resultado['dermason_como_sira']}")
        print(f"Erros SIRA → DERMASON: {resultado['sira_como_dermason']}")
        print("Matriz de confusão (linhas=real, colunas=previsto):")
        print(pd.DataFrame(matriz, index=rotulos, columns=rotulos).to_string())

    destino = ROOT / "resultados" / "estudo_dermason_sira.csv"
    destino.parent.mkdir(exist_ok=True)
    pd.DataFrame(resultados).to_csv(destino, index=False)
    print(f"\nResumo salvo em: {destino}")
    print("Experimento exploratório feito somente com dados de treinamento.")


if __name__ == "__main__":
    main()
