"""Configurar os classificadores

DECIDE: quais algoritmos e parâmetros utilizar"""


from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# NAO SEI SE PARAMETROS FAZEM SENTIDO !!1
# E SE ADICIONARMOS PREPROCESSAMENTE MAIS ESPECIFICO PRA CADA MODELO, TEM QUE MUDAR !!!1


def get_model_configs() -> dict:
    """Retorna os classificadores e suas configurações experimentais.
    
    Retorna: dicionário com configurações dos modelos"""

    return {
        "knn": {
            "estimator": KNeighborsClassifier(),
            "scale_features": True,
            "param_grid": {
                "classifier__n_neighbors": [3, 7]
            }
        },

        "svm": {
            "estimator": SVC(kernel="rbf"),
            "scale_features": True,
            "param_grid": {
                "classifier__C": [1, 10]
            }
        },

        "random_forest": {
            "estimator": RandomForestClassifier(random_state=42),
            "scale_features": False,
            "param_grid": {
                "classifier__n_estimators": [100, 300]
            }
        },

        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=2000),
            "scale_features": True,
            "param_grid": {
                "classifier__C": [0.1, 10]
            }
        }
    }