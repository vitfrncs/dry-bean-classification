"""Executa o fluxo completo de classificação do dataset Dry Bean."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.dry_bean.data import load_dataset, remove_duplicates, split_dataset
from src.dry_bean.experiments import run_experiments
from src.dry_bean.visualisation import save_confusion_matrix

# Candidatos à remoção identificados na EDA (hipótese experimental).
REDUNDANT_COLUMNS = ["ConvexArea", "EquivDiameter"]


def evaluate_results(results, X_test, y_test, experiment_name):
    """Avalia no teste os modelos já selecionados pela validação cruzada."""
    print(f"\n=== Avaliação final: {experiment_name} ===")

    for name, result in results.items():
        best_model = result["best_model"]
        y_pred = best_model.predict(X_test[result["columns"]])

        print(f"\nModelo: {name}")
        print(f"Cenário escolhido: {result['scenario']}")
        print(f"Melhores parâmetros: {result['best_params']}")
        print(f"Melhor F1 macro na validação cruzada: {result['best_score']:.4f}")
        print(f"Acurácia no teste: {accuracy_score(y_test, y_pred):.4f}")
        print(f"F1 macro no teste: {f1_score(y_test, y_pred, average='macro'):.4f}")

        caminho = save_confusion_matrix(y_test, y_pred, name)
        print(f"Matriz de confusão salva em: {caminho}")
        print(classification_report(y_test, y_pred, zero_division=0))

    best_name = max(results, key=lambda name: results[name]["best_score"])
    print(f"\nMelhor modelo pela validação: {best_name}")
    return best_name, results[best_name]["best_score"]


def compare_parameters_on_test(baseline_results, X_train, y_train, X_test, y_test):
    """Compara no teste as duas parametrizações fixadas antes da avaliação.

    Esta comparação é descritiva: não deve ser usada para escolher parâmetros
    nem para modificar o protocolo depois de observar os resultados do teste.
    """
    print("\n=== Comparação complementar: parâmetros no teste (baseline) ===")
    rows = []

    for name, result in baseline_results.items():
        cv_results = result["cv_results"]

        for params, cv_mean, cv_std in zip(
            cv_results["params"],
            cv_results["mean_test_score"],
            cv_results["std_test_score"]
        ):
            # Reajusta a configuração usando todo o TREINO; não altera o GridSearchCV.
            model = clone(result["best_model"])
            model.set_params(**params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)
            f1_macro = f1_score(y_test, y_pred, average="macro")
            print(f"{name} | {params} | "
                  f"F1 CV = {cv_mean:.4f} ± {cv_std:.4f} | "
                  f"Acurácia teste = {accuracy:.4f} | F1 teste = {f1_macro:.4f}")

            rows.append({
                "modelo": name,
                "cenario": "16_atributos_sem_SMOTE",
                "parametros": str(params),
                "melhor_parametro_cv_baseline": params == result["best_params"],
                "f1_macro_cv_medio": cv_mean,
                "f1_macro_cv_desvio": cv_std,
                "acuracia_teste": accuracy,
                "f1_macro_teste": f1_macro,
            })

    output_dir = Path("resultados")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "comparacao_parametros_teste.csv"
    pd.DataFrame(rows).to_csv(output_file, index=False)
    print(f"\nComparação de parametrizações salva em: {output_file}")
    print("A seleção dos melhores parâmetros continua sendo feita pela validação cruzada.")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Executa os experimentos de classificação Dry Bean."
    )
    parser.add_argument(
        "--balanceamento", choices=["nenhum", "smote", "ambos"],
        default="nenhum", help="Escolha nenhum, smote ou ambos."
    )
    parser.add_argument(
        "--atributos", choices=["todos", "reduzidos", "ambos"],
        default="todos", help="Escolha 16 atributos, 14 atributos ou ambos."
    )
    parser.add_argument(
        "--avaliar-teste", action="store_true",
        help="Avalia no teste só depois da seleção por validação cruzada."
    )
    parser.add_argument(
        "--comparar-parametros-teste", action="store_true",
        help="Além dos modelos selecionados, avalia as duas parametrizações "
             "de cada algoritmo no baseline (16 atributos, sem SMOTE)."
    )
    args = parser.parse_args()
    if args.comparar_parametros_teste and not args.avaliar_teste:
        parser.error("--comparar-parametros-teste exige --avaliar-teste")
    if (args.comparar_parametros_teste
            and (args.atributos not in ("todos", "ambos")
                 or args.balanceamento not in ("nenhum", "ambos"))):
        parser.error("A comparação de parâmetros no teste exige incluir "
                     "o baseline: --atributos todos/ambos e "
                     "--balanceamento nenhum/ambos")

    print("Carregando dataset...")
    df = load_dataset()
    print(f"Linhas carregadas: {len(df)}")

    df = remove_duplicates(df)
    print(f"Linhas após remoção de duplicatas: {len(df)}")

    X_train, X_test, y_train, y_test = split_dataset(df)
    print(f"Treino: {len(X_train)} linhas | Teste reservado: {len(X_test)} linhas")

    # Mantemos a opção de balanceamento criada no código original.
    modes = (
        [("sem_SMOTE", False), ("com_SMOTE", True)]
        if args.balanceamento == "ambos"
        else [("com_SMOTE" if args.balanceamento == "smote" else "sem_SMOTE",
               args.balanceamento == "smote")]
    )

    all_columns = list(X_train.columns)
    reduced_columns = [c for c in all_columns if c not in REDUNDANT_COLUMNS]
    feature_modes = (
        [("16_atributos", all_columns), ("14_atributos", reduced_columns)]
        if args.atributos == "ambos"
        else [("14_atributos", reduced_columns)] if args.atributos == "reduzidos"
        else [("16_atributos", all_columns)]
    )

    if args.atributos != "todos":
        for column in REDUNDANT_COLUMNS:
            print(f"Correlação no treino (Area x {column}): "
                  f"{X_train['Area'].corr(X_train[column]):.4f}")

    selected = {}  # Melhor configuração por algoritmo, escolhida SEM usar teste.
    baseline_results = None  # Guarda os dois parâmetros do baseline para comparação final.
    validation_rows = []

    for feature_name, columns in feature_modes:
        for experiment_name, use_smote in modes:
            scenario = f"{feature_name}_{experiment_name}"
            print(f"\nExecutando GridSearchCV: {scenario}...")
            results = run_experiments(X_train[columns], y_train, use_smote=use_smote)
            if feature_name == "16_atributos" and not use_smote:
                baseline_results = results

            for name, result in results.items():
                cv_results = result["cv_results"]
                print(f"\nModelo: {name}")
                for params, mean, std in zip(
                    cv_results["params"],
                    cv_results["mean_test_score"],
                    cv_results["std_test_score"]
                ):
                    print(f"{params}: F1-macro = {mean:.4f} ± {std:.4f}")
                    validation_rows.append({
                        "cenario": scenario, "modelo": name,
                        "parametros": str(params), "f1_macro_medio": mean,
                        "desvio_padrao": std
                    })

                if name not in selected or result["best_score"] > selected[name]["best_score"]:
                    selected[name] = {
                        **result, "columns": columns, "scenario": scenario
                    }

    output_dir = Path("resultados")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "resultados_validacao.csv"
    pd.DataFrame(validation_rows).to_csv(output_file, index=False)
    print(f"\nTabela de validação salva em: {output_file}")

    print("\n=== Melhores configurações segundo a validação ===")
    for name, result in selected.items():
        print(f"{name}: {result['scenario']} | {result['best_params']} | "
              f"F1-macro = {result['best_score']:.4f}")

    if args.avaliar_teste:
        evaluate_results(selected, X_test, y_test, "modelos selecionados pela validação")
        if args.comparar_parametros_teste:
            compare_parameters_on_test(
                baseline_results, X_train, y_train, X_test, y_test
            )
    else:
        print("\nO conjunto de teste não foi utilizado nesta execução.")
        print("Depois de decidir o protocolo, execute com --avaliar-teste para a avaliação final.")


if __name__ == "__main__":
    main()