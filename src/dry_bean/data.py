from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo 
import pandas as pd

def load_dataset():
    """Carrega o dataset do repositório UCI
    
    Retorna: pd.DataFrame com as colunas de features e a coluna alvo (classe)"""
    dataset = fetch_ucirepo(id=602)

    X = dataset.data.features
    y = dataset.data.targets

    return pd.concat([X, y], axis=1)

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates()

def split_dataset(df, test_size=0.2, random_state=42):
    """Divide o dataset em conjutos estratificados de treino e teste.
    
    Retorna: tupla (X_train, X_test, y_train, Y_test)"""

    # coluna alvo:
    y = df["Class"]
    # features:
    X = df.drop(columns=["Class"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state,stratify=y)
    return X_train, X_test, y_train, y_test