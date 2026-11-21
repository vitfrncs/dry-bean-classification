"""Estudo complementar: até quanto reduzir atributos correlacionados no Dry Bean?

Execute na raiz do projeto:
    python notebooks/estudo_reducao_atributos.py

Compara KNN e SVM em 3 cenários, usando SOMENTE o treino do projeto.
Não modifica run.py, os modelos finais nem utiliza o conjunto de teste.
"""

from pathlib import Path
import sys

# Aceita o script em notebooks/ (recomendado) ou na raiz do repositório.
PASTA_SCRIPT = Path(__file__).resolve().parent
ROOT = PASTA_SCRIPT if (PASTA_SCRIPT / "src").exists() else PASTA_SCRIPT.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dry_bean.data import load_dataset, remove_duplicates, split_dataset


class RemoverCorrelacionados(BaseEstimator, TransformerMixin):
    """Mantém colunas em ordem, descartando correlação absoluta >= limiar.

    O filtro é ajustado *dentro* de cada fold, somente com seu treino.
    A escolha depende da ordem dos atributos e não usa o rótulo da classe.
    """

    def __init__(self, limiar=0.95):
        self.limiar = limiar

    def fit(self, X, y=None):
        if not 0 < self.limiar < 1:
            raise ValueError("O limiar de correlação deve estar entre 0 e 1.")

        correlacoes = X.corr().abs()
        manter = []
        for coluna in X.columns:
            if all(correlacoes.loc[coluna, escolhida] < self.limiar for escolhida in manter):
                manter.append(coluna)
        self.colunas_ = manter
        return self

    def transform(self, X):
        return X.loc[:, self.colunas_]


def main():
    df = remove_duplicates(load_dataset())
    X_train, _, y_train, _ = split_dataset(df)
    print(f"Dados de treino: {len(X_train)} instâncias, {X_train.shape[1]} atributos")
    print("O conjunto de teste NÃO será utilizado.\n")

    # Mesmo conjunto com 14 atributos utilizado nos experimentos principais.
    remover = {"ConvexArea", "EquivDiameter"}
    colunas_14 = [col for col in X_train.columns if col not in remover]
    if len(X_train.columns) != 16 or len(colunas_14) != 14:
        raise ValueError("As colunas do dataset não correspondem ao Dry Bean esperado.")

    modelos = {
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
        "SVM (C=10)": SVC(kernel="rbf", C=10, gamma="scale"),
    }
    cenarios = [
        ("16 atributos", list(X_train.columns), False),
        ("14 atributos", colunas_14, False),
        ("Redução por correlação", list(X_train.columns), True),
    ]

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados = []
    detalhes_selecao = []

    for modelo_nome, classificador in modelos.items():
        for cenario_nome, colunas, automatico in cenarios:
            etapas = []
            if automatico:
                etapas.append(("filtro_correlacao", RemoverCorrelacionados(limiar=0.95)))
            etapas.extend([
                ("padronizacao", StandardScaler()),
                ("classificador", classificador),
            ])
            pipeline = Pipeline(etapas)

            resultado_cv = cross_validate(
                pipeline, X_train[colunas], y_train, cv=folds,
                scoring={"f1_macro": "f1_macro", "acuracia": "accuracy"},
                return_estimator=True, n_jobs=2,
            )

            if automatico:
                colunas_por_fold = [
                    est.named_steps["filtro_correlacao"].colunas_
                    for est in resultado_cv["estimator"]
                ]
                quantidades = [len(cs) for cs in colunas_por_fold]
                for fold, selecionadas in enumerate(colunas_por_fold, start=1):
                    detalhes_selecao.append({
                        "modelo": modelo_nome,
                        "fold": fold,
                        "n_atributos": len(selecionadas),
                        "atributos_mantidos": ", ".join(selecionadas),
                    })
                n_atributos = f"{min(quantidades)}–{max(quantidades)}"
            else:
                n_atributos = str(len(colunas))

            linha = {
                "modelo": modelo_nome,
                "cenario": cenario_nome,
                "n_atributos": n_atributos,
                "f1_macro_medio": np.mean(resultado_cv["test_f1_macro"]),
                "f1_macro_desvio": np.std(resultado_cv["test_f1_macro"]),
                "acuracia_media": np.mean(resultado_cv["test_acuracia"]),
            }
            resultados.append(linha)
            print(
                f"{modelo_nome:12s} | {cenario_nome:23s} | "
                f"atributos: {n_atributos:>5s} | "
                f"F1-macro: {linha['f1_macro_medio']:.4f} ± {linha['f1_macro_desvio']:.4f}"
            )

    pasta_resultados = ROOT / "resultados"
    pasta_resultados.mkdir(parents=True, exist_ok=True)
    tabela = pd.DataFrame(resultados)
    tabela.to_csv(pasta_resultados / "estudo_reducao_atributos.csv", index=False)
    pd.DataFrame(detalhes_selecao).to_csv(
        pasta_resultados / "atributos_selecionados_por_fold.csv", index=False
    )

    # Figura simples, pronta para discussão no relatório.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    nomes = [c[0] for c in cenarios]
    x = np.arange(len(nomes))
    largura = 0.36
    for i, modelo_nome in enumerate(modelos):
        linhas = tabela[tabela["modelo"] == modelo_nome].set_index("cenario").loc[nomes]
        ax.bar(
            x + (i - 0.5) * largura,
            linhas["f1_macro_medio"], largura,
            yerr=linhas["f1_macro_desvio"], capsize=4,
            label=modelo_nome,
        )
    ax.set_xticks(x, nomes)
    ax.set_ylabel("F1-macro médio (validação cruzada)")
    ax.set_title("Efeito da redução de atributos — Dry Bean")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(pasta_resultados / "estudo_reducao_atributos.png", dpi=200)
    plt.close(fig)

    # Ajuste ao treino completo apenas para inspecionar as colunas escolhidas.
    # Na validação acima, a seleção foi refeita em cada fold.
    filtro = RemoverCorrelacionados(limiar=0.95).fit(X_train)
    excluidas = [c for c in X_train.columns if c not in filtro.colunas_]
    print("\nNo treino completo, limiar |r| >= 0.95:")
    print(f"Mantidos ({len(filtro.colunas_)}): {', '.join(filtro.colunas_)}")
    print(f"Removidos ({len(excluidas)}): {', '.join(excluidas)}")
    print(f"\nArquivos salvos em: {pasta_resultados}/")
    print("Estudo exploratório: NÃO usar estes resultados para escolher algo pelo teste.")


if __name__ == "__main__":
    main()
