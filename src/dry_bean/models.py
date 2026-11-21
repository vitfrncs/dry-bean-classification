"""Configurar os classificadores

DECIDE: quais algoritmos e parâmetros utilizar"""


from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# NAO SEI SE PARAMETROS FAZEM SENTIDO !!!
# E SE ADICIONARMOS PREPROCESSAMENTE MAIS ESPECIFICO PRA CADA MODELO, TEM QUE MUDAR !!!1


def get_model_configs():
    """Retorna cada modelo com duas configurações de um hiperparâmetro."""
    return {
        "knn": {
            "estimator": KNeighborsClassifier(),
            "scale_features": True,
            "param_grid": {
                "classifier__n_neighbors": [3, 15],
            },
        },
        "svm": {
            "estimator": SVC(kernel="rbf", gamma="scale"),
            "scale_features": True,
            "param_grid": {
                "classifier__C": [0.1, 10],
            },
        },
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=2000),
            "scale_features": True,
            "param_grid": {
                "classifier__C": [0.1, 10],
            },
        },
        "decision_tree": {
            "estimator": DecisionTreeClassifier(random_state=42),
            "scale_features": False,
            "param_grid": {
                "classifier__max_depth": [10, None],
            },
        },
    }