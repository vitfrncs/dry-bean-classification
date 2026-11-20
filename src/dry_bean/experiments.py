"""Executar validação cruzada (ACHO?), selecionar hiperparâmetros e avaliar os modelos

DECIDE: como treinar, validar e comparar modelos"""

# ESSE EU COPIEI DO CHATGPT NAO REVISEI NADA NENHUM PENSAMENTO PASSOU POR ESSE CEREBRO

"""Execução e avaliação dos experimentos de classificação."""

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .models import get_model_configs
from .preprocessing import build_pipeline


def run_experiments(X_train, y_train, use_smote=False):
    """Executa a busca de hiperparâmetros com validação cruzada estratificada."""

    configs = get_model_configs()
    results = {}

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for name, config in configs.items():
        pipeline = build_pipeline(
            estimator=config["estimator"],
            scale_features=config["scale_features"],
            use_smote=use_smote
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["param_grid"],
            scoring="f1_macro",
            cv=cv,
            n_jobs=2
        )

        search.fit(X_train, y_train)

        results[name] = {
            "best_model": search.best_estimator_,
            "best_params": search.best_params_,
            "best_score": search.best_score_,
            "cv_results": search.cv_results_
        }

    return results