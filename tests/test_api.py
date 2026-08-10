"""
Testes da API

Aqui eu testo os principais comportamentos da API de recomendações, verificando desde o funcionamento básico até casos de cold start, filtros e validações dos parâmetros.

"""


def test_health(app_client):
    resp = app_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["products_loaded"] == 4
    assert body["known_users"] == 2  # u_1 e u_3 têm eventos no fixture


def test_recommendations_usuario_conhecido(app_client):
    resp = app_client.get("/recommendations/u_1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == "u_1"
    assert body["cold_start"] is False
    assert body["count"] == len(body["recommendations"])
    # scores devem vir ordenados desc
    scores = [r["score"] for r in body["recommendations"]]
    assert scores == sorted(scores, reverse=True)


def test_exclude_purchased_por_padrao(app_client):
    # u_1 comprou p_001 -> não deve aparecer no ranking por default
    resp = app_client.get("/recommendations/u_1")
    product_ids = [r["product_id"] for r in resp.json()["recommendations"]]
    assert "p_001" not in product_ids


def test_exclude_purchased_false_inclui_produto_comprado(app_client):
    resp = app_client.get("/recommendations/u_1?exclude_purchased=false")
    product_ids = [r["product_id"] for r in resp.json()["recommendations"]]
    assert "p_001" in product_ids


def test_cold_start_usuario_desconhecido_retorna_200_com_flag(app_client):
    resp = app_client.get("/recommendations/usuario_que_nunca_existiu")
    assert resp.status_code == 200
    body = resp.json()
    assert body["cold_start"] is True
    assert body["ranking_strategy"] == "cold_start_popularity"
    assert body["count"] > 0  # ainda recebe recomendações (fallback explícito por popularidade/rating)


def test_cold_start_nao_usa_scoring_do_modelo(app_client):
    # p_004 tem o pior avg_rating (2.5) e popularity_score (0.1) do fixture
    # -> nunca deveria ficar em primeiro no fallback de cold start
    resp = app_client.get("/recommendations/usuario_que_nunca_existiu?exclude_purchased=false")
    top = resp.json()["recommendations"][0]
    assert top["product_id"] != "p_004"


def test_usuario_conhecido_usa_ranking_strategy_model(app_client):
    resp = app_client.get("/recommendations/u_1")
    assert resp.json()["ranking_strategy"] == "model"


def test_limit_respeitado(app_client):
    resp = app_client.get("/recommendations/u_1?limit=2")
    assert len(resp.json()["recommendations"]) <= 2


def test_limit_invalido_retorna_422(app_client):
    resp = app_client.get("/recommendations/u_1?limit=0")
    assert resp.status_code == 422
    resp = app_client.get("/recommendations/u_1?limit=1000")
    assert resp.status_code == 422


def test_user_id_vazio_retorna_422(app_client):
    resp = app_client.get("/recommendations/%20")
    assert resp.status_code == 422
