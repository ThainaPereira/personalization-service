"""
Fixtures dos testes

Aqui eu preparo os dados e recursos que serão usados nos testes automatizados da aplicação.

A ideia é não depender dos dados reais do projeto: eu crio produtos, eventos e um modelo simples de teste para verificar se a API e suas funções estão funcionando corretamente.

"""


import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def products_df():
    return pd.DataFrame(
        [
            {"product_id": "p_001", "category": "livros", "price": 50.0, "avg_rating": 4.5, "popularity_score": 0.8},
            {"product_id": "p_002", "category": "livros", "price": 30.0, "avg_rating": 3.0, "popularity_score": 0.2},
            {"product_id": "p_003", "category": "beleza", "price": 100.0, "avg_rating": 4.0, "popularity_score": 0.5},
            {"product_id": "p_004", "category": "esporte", "price": 200.0, "avg_rating": 2.5, "popularity_score": 0.1},
        ]
    )


@pytest.fixture
def events_df():
    # u_1: 2x livros (p_001), 1x beleza (p_003) -> afinidade = livros
    # u_2: 1x livros, 1x esporte -> empate 1x1, desempate por recencia
    # u_3: só comprou p_002 (usado para testar exclude_purchased)
    rows = [
        {"user_id": "u_1", "product_id": "p_001", "event_type": "view", "timestamp": "2026-01-01 00:00:00"},
        {"user_id": "u_1", "product_id": "p_001", "event_type": "purchase", "timestamp": "2026-01-01 01:00:00"},
        {"user_id": "u_1", "product_id": "p_003", "event_type": "view", "timestamp": "2026-01-01 02:00:00"},
        {"user_id": "u_2", "product_id": "p_001", "event_type": "view", "timestamp": "2026-01-01 00:00:00"},
        {"user_id": "u_2", "product_id": "p_004", "event_type": "view", "timestamp": "2026-01-02 00:00:00"},
        {"user_id": "u_3", "product_id": "p_002", "event_type": "purchase", "timestamp": "2026-01-01 00:00:00"},
    ]
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "model"
    data_dir.mkdir()
    model_dir.mkdir()

    products_csv = (
        "product_id,category,price,avg_rating,popularity_score\n"
        "p_001,livros,50.0,4.5,0.8\n"
        "p_002,livros,30.0,3.0,0.2\n"
        "p_003,beleza,100.0,4.0,0.5\n"
        "p_004,esporte,200.0,2.5,0.1\n"
    )
    events_csv = (
        "user_id,product_id,event_type,timestamp\n"
        "u_1,p_001,view,2026-01-01 00:00:00\n"
        "u_1,p_001,purchase,2026-01-01 01:00:00\n"
        "u_1,p_003,view,2026-01-01 02:00:00\n"
        "u_3,p_002,purchase,2026-01-01 00:00:00\n"
    )
    (data_dir / "products.csv").write_text(products_csv)
    (data_dir / "events.csv").write_text(events_csv)

    feature_cols = ["interactions", "price", "avg_rating", "popularity_score", "user_affinity_match"]
    X = np.array([[1, 50, 4.5, 0.8, 1], [0, 200, 2.0, 0.1, 0], [3, 30, 3.5, 0.5, 1]])
    y = np.array([1, 0, 1])
    scaler = StandardScaler().fit(X)
    model = LogisticRegression().fit(scaler.transform(X), y)
    with open(model_dir / "model.pkl", "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "feature_cols": feature_cols}, f)
    (model_dir / "model_card.json").write_text('{"model_name": "test_model", "version": "0.0.1"}')

    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("MODEL_DIR", str(model_dir))

    # importa DEPOIS de setar as envs, para app/config.py ler os paths corretos
    import importlib

    from app import config as config_module

    importlib.reload(config_module)
    from app import main as main_module

    importlib.reload(main_module)

    from fastapi.testclient import TestClient

    with TestClient(main_module.app) as client:
        yield client
