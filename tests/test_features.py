"""
Testes do pipeline e do ranking

Aqui eu testo as funções responsáveis por contar interações, identificar afinidade dos usuários, registrar compras e calcular o ranking de usuários sem histórico.

"""



from app.data_pipeline import (
    build_interaction_counts,
    build_purchased_sets,
    build_user_affinity,
)
from app.recommender import cold_start_score


def test_interaction_counts_conta_todos_os_tipos_de_evento(events_df):
    counts = build_interaction_counts(events_df)
    # u_1 interagiu 2x com p_001 (view + purchase)
    assert counts[("u_1", "p_001")] == 2
    assert counts[("u_1", "p_003")] == 1
    assert counts.get(("u_1", "p_004"), 0) == 0  # par sem histórico -> ausente/0


def test_affinity_pega_categoria_com_mais_interacoes(events_df, products_df):
    affinity = build_user_affinity(events_df, products_df)
    # u_1: 2 eventos em livros (p_001), 1 em beleza (p_003) -> livros
    assert affinity["u_1"] == "livros"


def test_affinity_desempata_por_recencia(events_df, products_df):
    affinity = build_user_affinity(events_df, products_df)
    # u_2: 1 evento em livros (00:00), 1 evento em esporte (dia seguinte, mais recente)
    # -> empate 1x1, critério de desempate = mais recente -> esporte
    assert affinity["u_2"] == "esporte"


def test_usuario_sem_eventos_nao_aparece_no_affinity_dict(events_df, products_df):
    affinity = build_user_affinity(events_df, products_df)
    assert "u_999" not in affinity  # cold start: tratado no recommender, não aqui


def test_purchased_sets(events_df):
    purchased = build_purchased_sets(events_df)
    assert purchased["u_1"] == {"p_001"}
    assert purchased["u_3"] == {"p_002"}
    assert "u_2" not in purchased  # u_2 não comprou nada


def test_cold_start_score_favorece_rating_e_popularidade(products_df):
    scores = cold_start_score(products_df)
    ranked_ids = products_df.loc[scores.sort_values(ascending=False).index, "product_id"].tolist()
    # p_001: melhor rating (4.5) e melhor popularidade (0.8) do fixture -> deve vencer
    assert ranked_ids[0] == "p_001"
    # p_004: pior rating (2.5) e pior popularidade (0.1) -> deve ficar por último
    assert ranked_ids[-1] == "p_004"


def test_cold_start_score_nao_falha_com_ratings_identicos():
    import pandas as pd

    df = pd.DataFrame(
        [
            {"avg_rating": 4.0, "popularity_score": 0.3},
            {"avg_rating": 4.0, "popularity_score": 0.9},
        ]
    )
    scores = cold_start_score(df)
    assert scores.iloc[1] > scores.iloc[0]  # desempata pela popularidade
