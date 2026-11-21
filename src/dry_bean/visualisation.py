"""Funções para visualizar resultados dos experimentos de classificação."""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(y_true, y_pred, model_name, output_dir="resultados"):
    """Salva a matriz de confusão de um classificador no conjunto de teste."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    classes = sorted(set(y_true) | set(y_pred))
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=classes, ax=ax, xticks_rotation=45,
        colorbar=False, values_format="d"
    )
    ax.set_title(f"Matriz de confusão — {model_name}")
    fig.tight_layout()
    caminho = output_dir / f"matriz_confusao_{model_name}.png"
    fig.savefig(caminho, dpi=160)
    plt.close(fig)
    return caminho