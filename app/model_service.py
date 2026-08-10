"""
Serviço do modelo

Aqui eu cuido da parte responsável por carregar o modelo treinado, montar as features e gerar o score das recomendações.

A ideia principal é que o serviço não precise saber antecipadamente a ordem das features. Essa informação vem do próprio model.pkl, deixando o código mais flexível caso o modelo seja treinado novamente no futuro.

"""
from __future__ import annotations

import logging
import pickle
from typing import Callable

import numpy as np
import pandas as pd

from app.data_pipeline import FeatureStore

# Configuro o logger para acompanhar problemas durante o carregamento e uso do modelo.
logger = logging.getLogger("personalization_service.model_service")

#Builders das features
# Aqui eu cadastro como cada feature do modelo deve ser calculada.
# Dessa forma, se eu adicionar uma nova feature no futuro, basta criar um novo builder aqui sem precisar alteraro restante do pipeline.
FEATURE_BUILDERS: dict[str, Callable[[str, pd.DataFrame, FeatureStore], pd.Series]] = {
    # Quantidade de interações do usuário com cada produto.
    "interactions": lambda user_id, candidates, store: candidates["product_id"].map(
        lambda pid: store.interactions(user_id, pid)
    ),
    "price": lambda user_id, candidates, store: candidates["price"], # Preço de cada produto.
    "avg_rating": lambda user_id, candidates, store: candidates["avg_rating"], # Nota média de cada produto.
    "popularity_score": lambda user_id, candidates, store: candidates["popularity_score"], # Popularidade de cada produto.
# Indica se a categoria do produto combina com a categoria de maior afinidade do usuário.
    "user_affinity_match": lambda user_id, candidates, store: (
        candidates["category"] == store.affinity_category(user_id)
    ).astype(int),
}

#Erros específicos do modelo
# Crio erros específicos para conseguir diferenciar problemas no artefato do modelo de problemas durante o scoring.
class ModelArtifactError(Exception):
    pass


class ModelScoringError(Exception):
    """ Erro relacionado ao uso das features ou do modelo durante a geração dos scores """

# Carregamento do modelo
def load_model_artifact(path) -> dict:
    with open(path, "rb") as f:
        artifact = pickle.load(f)

    for key in ("model", "scaler", "feature_cols"):
        if key not in artifact:
            raise ModelArtifactError(f"model.pkl não contém a chave esperada '{key}'")

    feature_cols = artifact["feature_cols"]
    if not isinstance(feature_cols, (list, tuple)) or not feature_cols:
        raise ModelArtifactError("model.pkl: feature_cols deve ser uma lista não vazia")
    if len(set(feature_cols)) != len(feature_cols):
        raise ModelArtifactError("model.pkl: feature_cols contém nomes duplicados")

    unknown = [c for c in feature_cols if c not in FEATURE_BUILDERS]
    if unknown:
        raise ModelArtifactError(
            f"feature_cols do model.pkl inclui features sem builder implementado: {unknown}"
        )
    expected_count = len(feature_cols)
    for component_name in ("scaler", "model"):
        component = artifact[component_name]
        component_features = getattr(component, "n_features_in_", None)
        if component_features is not None and component_features != expected_count:
            raise ModelArtifactError(
                f"model.pkl: {component_name} espera {component_features} features, "
                f"mas feature_cols contém {expected_count}"
            )

    if not hasattr(artifact["scaler"], "transform") or not hasattr(artifact["model"], "predict_proba"):
        raise ModelArtifactError("model.pkl: scaler deve expor transform e model deve expor predict_proba")
    return artifact

# Montagem da matriz de features
def build_feature_matrix(user_id: str, candidates_df: pd.DataFrame, feature_store: FeatureStore, feature_cols: list[str]) -> pd.DataFrame:
    columns = {name: FEATURE_BUILDERS[name](user_id, candidates_df, feature_store) for name in feature_cols}
    matrix = pd.DataFrame(columns, index=candidates_df.index)
    return matrix[feature_cols]  # Garanto que a ordem das colunas seja exatamente a mesma utilizada pelo modelo durante o treinamento.

# Geração dos scores
def score_candidates(user_id: str, candidates_df: pd.DataFrame, feature_store: FeatureStore, artifact: dict) -> np.ndarray:
    """Calcula a probabilidade de compra para cada produto candidato."""
    if candidates_df.empty: # Se não houver produtos candidatos, não tenho nada para pontuar.
        return np.array([])

    X = build_feature_matrix(user_id, candidates_df, feature_store, artifact["feature_cols"])
    if X.isna().any().any() or not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ModelScoringError("a matriz de features contém valores ausentes ou não finitos")

    try:
        # Pego o scaler utilizado no treinamento.
        scaler = artifact["scaler"]
        scaler_input = X if hasattr(scaler, "feature_names_in_") else X.to_numpy()
        X_scaled = scaler.transform(scaler_input)
        probabilities = artifact["model"].predict_proba(X_scaled)
    except (TypeError, ValueError) as exc:
        raise ModelScoringError(f"falha ao aplicar scaler/modelo: {exc}") from exc

    classes = np.asarray(getattr(artifact["model"], "classes_", []))
    positive_index = np.flatnonzero(classes == 1)
    if len(positive_index) != 1:
        raise ModelScoringError(
            f"modelo não possui uma única classe positiva codificada como 1; classes={classes.tolist()}"
        )
    scores = probabilities[:, positive_index[0]]
    if not np.isfinite(scores).all():
        raise ModelScoringError("modelo retornou scores não finitos")
    return scores
