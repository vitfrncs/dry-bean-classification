"""Definir transformações e pipelines

DECIDE: quais transformações aplicar"""

# Falaram pra usar Pipeline em vez de criar quatro funções diferentes pra cada classificador
# achei chocante ! 

# versão basica que só tem tratamneto das escalas
# depois tem que ver se vale a pena adicionar: tratamento de outliers, balanceamento de classes
# selção de atributos e transformações logaritmas 


from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline


def build_pipeline(classifier, scale_features=False):
    """Constrói pipeline de classificação com padronização
        Args:
            classifier: Classificador compatível com a API do scikit-learn.
            scale_features: Indica se os atributos devem ser padronizados.

        Retorna:
            pipeline configurado com o classificador e as transformações.
    """
    passos = []

    if scale_features:
        passos.append(("scaler", StandardScaler()))

    passos.append(("classifier", estimator))

    return Pipeline(passos)
