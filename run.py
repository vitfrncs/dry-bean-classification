"""Executa o fluxo completo de classificação do dataset Dry Bean."""

import argparse

from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.dry_bean.data import load_dataset, remove_duplicates, split_dataset
from src.dry_bean.experiments import run_experiments


def evaluate_results(results, X_test, y_test, experiment_name):
    print(f"\n=== Experimento: {experiment_name} ===")

    for name, result in results.items():
        best_model = result["best_model"]
        y_pred = best_model.predict(X_test)

        print(f"\nModelo: {name}")
        print(f"Melhores parâmetros: {result['best_params']}")
        print(f"Melhor F1 macro na validação cruzada: {result['best_score']:.4f}")
        print(f"Acurácia no teste: {accuracy_score(y_test, y_pred):.4f}")
        print(f"F1 macro no teste: {f1_score(y_test, y_pred, average='macro'):.4f}")

    best_name = max(results, key=lambda name: results[name]["best_score"])
    best_model = results[best_name]["best_model"]
    y_pred = best_model.predict(X_test)

    print(f"\nMelhor modelo pela validação: {best_name}")
    print(classification_report(y_test, y_pred))

    return best_name, results[best_name]["best_score"]


def main():
    parser = argparse.ArgumentParser(
        description="Executa os experimentos de classificação Dry Bean."
    )
    parser.add_argument(
        "--balanceamento",
        choices=["nenhum", "smote", "ambos"],
        default="nenhum",
        help="Use python run.py --balanceamento [nenhum | smote | ambos]"
    )
    # ISSO É MT CHIQUE! USA ASSIM:
    # python run.py --balanceamento nenhum    -> sem aumento de dados 
    # python run.py --balanceamento smote     -> com aumento de dados
    # python run.py --balanceamento ambos     -> duas rodagens
    # Engraçado que usar smote não mudou em nada ! 

    args = parser.parse_args()

    print("Carregando dataset...")
    df = load_dataset()
    print(f"Linhas carregadas: {len(df)}")

    df = remove_duplicates(df)
    print(f"Linhas após remoção de duplicatas: {len(df)}")

    X_train, X_test, y_train, y_test = split_dataset(df)
    print(
        f"Treino: {len(X_train)} linhas | "
        f"Teste: {len(X_test)} linhas"
    )

    modes = (
        [("sem_SMOTE", False), ("com_SMOTE", True)]
        if args.balanceamento == "ambos"
        else [
            (
                "com_SMOTE" if args.balanceamento == "smote" else "sem_SMOTE",
                args.balanceamento == "smote"
            )
        ]
    )

    for experiment_name, use_smote in modes:
        print(f"\nExecutando GridSearchCV: {experiment_name}...")
        results = run_experiments(X_train, y_train, use_smote=use_smote)
        evaluate_results(results, X_test, y_test, experiment_name)


if __name__ == "__main__":
    main()
