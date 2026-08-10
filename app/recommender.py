"""
Orquestração das recomendações

Aqui eu faço a parte principal da recomendação: seleciono os produtos candidatos, calculo o score e organizo o ranking.

Também trato o caso de cold start, que acontece quando o usuário ainda não possui histórico. Nesse caso, não uso o modelo de Machine Learning, porque não tenho informações suficientes sobre o usuário para calcular algumas das features personalizadas.

"""
from __future__ import annotations

import pandas as pd

from app.data_pipeline import FeatureStore
from app.model_service import score_candidates

# Defino os nomes das duas estratégias possíveis de ranking.
STRATEGY_MODEL = "model"
STRATEGY_COLD_START = "cold_start_popularity"

# Seleção dos candidatos
def get_candidates(user_id: str, feature_store: FeatureStore, exclude_purchased: bool) -> pd.DataFrame:
    candidates = feature_store.products_df # Começo considerando todos os produtos disponíveis.
    if exclude_purchased:
        purchased = feature_store.purchased_products(user_id)
        if purchased:
            candidates = candidates[~candidates["product_id"].isin(purchased)]
    return candidates
# Aqui eu basicamente defino quais produtos podem participar do ranking. Por padrão, produtos que o usuário já comprou podem ser removidos.

# Score para usuários sem histórico
def cold_start_score(candidates_df: pd.DataFrame) -> pd.Series:
    """
    Calcula um score simples para usuários que ainda não possuem histórico.

    Como não tenho informações sobre o usuário, não uso o modelo personalizado.
    Em vez disso, uso duas informações gerais: avaliação média e popularidade do produto.
    """
    rating_range = candidates_df["avg_rating"].max() - candidates_df["avg_rating"].min() # Normalizo a avaliação para ficar entre 0 e 1.
    if rating_range == 0:
        rating_norm = pd.Series(0.5, index=candidates_df.index)  # Se todos os produtos tiverem a mesma avaliação, considero todos neutros nesse critério.
    else:
        rating_norm = (candidates_df["avg_rating"] - candidates_df["avg_rating"].min()) / rating_range
    return 0.5 * rating_norm + 0.5 * candidates_df["popularity_score"]
# Combino avaliação e popularidade com o mesmo peso. Cada uma representa 50% do score final.
# A ideia aqui é simples: se eu não conheço o usuário, uso informações gerais dos produtos. Nesse caso, considero a avaliação e a popularidade, em vez de tentar inventar informações de personalização que não existem.

# Função principal de recomendação
def recommend(
    user_id: str,
    feature_store: FeatureStore,
    artifact: dict,
    limit: int,
    exclude_purchased: bool = True,
) -> dict:
    is_cold_start = not feature_store.is_known_user(user_id) # Primeiro verifico se o usuário possui histórico. Se não possuir, ele será tratado como cold start.

    candidates = get_candidates(user_id, feature_store, exclude_purchased) # Seleciono os produtos que podem participar da recomendação.
    if candidates.empty: # Se não houver nenhum candidato disponível, retorno uma resposta vazia.
        return {
            "user_id": user_id,
            "cold_start": is_cold_start,
            "ranking_strategy": STRATEGY_COLD_START if is_cold_start else STRATEGY_MODEL,
            "recommendations": [],
        }

    if is_cold_start:  # Para usuários sem histórico, uso o ranking baseado em popularidade e avaliação.
        scores = cold_start_score(candidates).to_numpy()
        strategy = STRATEGY_COLD_START
    else: # Para usuários conhecidos, uso o modelo de Machine Learning para calcular a probabilidade de compra.
        scores = score_candidates(user_id, candidates, feature_store, artifact)
        strategy = STRATEGY_MODEL

# Adiciono o score aos produtos e ordeno do maior # para o menor score.
    ranked = candidates.assign(score=scores).sort_values("score", ascending=False)

    top = ranked.head(limit) # Pego somente a quantidade de recomendações solicitada.
    recommendations = [ # Transformo os resultados em uma estrutura mais simples para ser retornada pela API.
        {
            "product_id": row.product_id,
            "category": row.category,
            "score": round(float(row.score), 6),
            "price": float(row.price),
            "avg_rating": float(row.avg_rating),
        }
        for row in top.itertuples()
    ]

    return { # Retorno as recomendações junto com algumas informações sobre como o ranking foi gerado.
        "user_id": user_id,
        "cold_start": is_cold_start,
        "ranking_strategy": strategy,
        "recommendations": recommendations,
    }
