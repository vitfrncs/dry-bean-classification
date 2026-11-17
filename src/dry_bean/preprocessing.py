"""Definir transformações e pipelines

DECIDE: quais transformações aplicar"""

# Falaram pra usar Pipeline em vez de criar quatro funções diferentes pra cada classificador
# achei chocante ! Bafônico

# versão basica que só tem tratamento das escalas
# depois tem que ver se vale a pena adicionar: tratamento de outliers, balanceamento de classes
# seleção de atributos e transformações logaritmas 

from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def build_pipeline(estimator, scale_features=False, use_smote=False):
    """Constrói pipeline de classificação com padronização e balanceamento opcionais.

        Args:
            estimator: Classificador compatível com a API do scikit-learn.
            scale_features: Indica se os atributos devem ser padronizados.
            use_smote: Indica se SMOTE deve ser aplicado apenas aos dados de treino.

        Retorna:
            pipeline configurado com o classificador e as transformações.
    """
    passos = []

    if scale_features:
        passos.append(("scaler", StandardScaler()))

    if use_smote:
        passos.append(("smote", SMOTE(random_state=42)))

    passos.append(("classifier", estimator))

    return Pipeline(passos)
