"""
Entrypoint da API

Aqui eu crio e configuro a API usando o FastAPI.

Esse arquivo é o ponto de entrada da aplicação: ele prepara os dados e o modelo quando o serviço inicia e depois disponibiliza os endpoints para consultar a saúde da aplicação e solicitar recomendações.

"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from app import config
from app.data_pipeline import build_feature_store
from app.model_service import ModelArtifactError, ModelScoringError, load_model_artifact
from app.recommender import recommend
from app.schemas import HealthResponse, RecommendationResponse

# Configuro os logs da aplicação para conseguir acompanhar o que está acontecendo durante a execução.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("personalization_service.main")

state: dict = {}

# Inicialização da aplicação
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Startup: construindo feature store a partir de %s / %s", config.EVENTS_PATH, config.PRODUCTS_PATH)
    state["feature_store"] = build_feature_store(config.EVENTS_PATH, config.PRODUCTS_PATH)

    logger.info("Startup: carregando model artifact de %s", config.MODEL_PATH)
    try:
        state["artifact"] = load_model_artifact(config.MODEL_PATH)
    except ModelArtifactError as e:
        logger.error("Falha ao carregar model.pkl: %s", e)
        raise

    state["model_card"] = json.loads(config.MODEL_CARD_PATH.read_text()) if config.MODEL_CARD_PATH.exists() else {}

    logger.info(
        "Startup concluído: %d produtos, %d usuários conhecidos",
        len(state["feature_store"].products_df),
        len(state["feature_store"].known_users),
    )
    yield
    state.clear()


app = FastAPI(
    title="Personalization Service",
    description="Serving de recomendações de produtos via modelo de propensão de compra",
    version="1.0.0",
    lifespan=lifespan,
)

# Criação da API
@app.get("/health", response_model=HealthResponse)
def health():
    fs = state.get("feature_store")
    card = state.get("model_card", {})
    if fs is None or state.get("artifact") is None:
        raise HTTPException(status_code=503, detail="Serviço ainda inicializando ou não inicializado corretamente")
    return HealthResponse(
        status="ok",
        model_name=card.get("model_name", "unknown"),
        model_version=card.get("version", "unknown"),
        products_loaded=len(fs.products_df),
        known_users=len(fs.known_users),
    )

# Health Check
@app.get(
    "/recommendations/{user_id}",
    response_model=RecommendationResponse,
    responses={503: {"description": "Serviço não inicializado"}},
)
def get_recommendations(
    user_id: str,
    limit: int = Query(config.DEFAULT_RECOMMENDATION_LIMIT, ge=1, le=config.MAX_RECOMMENDATION_LIMIT),
    exclude_purchased: bool = Query(
        config.EXCLUDE_PURCHASED_DEFAULT,
        description="Se true, remove do ranking produtos já comprados por esse usuário",
    ),
):
    fs = state.get("feature_store")
    artifact = state.get("artifact")
    if fs is None or artifact is None:
        raise HTTPException(status_code=503, detail="Serviço ainda inicializando")

    user_id = user_id.strip()
    if not user_id:
        raise HTTPException(status_code=422, detail="user_id não pode ser vazio")

    try:
        result = recommend(user_id, fs, artifact, limit=limit, exclude_purchased=exclude_purchased)
    except ModelScoringError as exc:
        logger.exception("Falha de contrato ao pontuar recomendações para user_id=%s", user_id)
        raise HTTPException(status_code=503, detail="Modelo temporariamente indisponível para pontuação") from exc
    result["count"] = len(result["recommendations"])
    return result
# O /health serve basicamente para verificar se a API, o modelo e os dados estão carregados corretamente.

# Endpoint de recomendações
@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    logger.exception("Erro não tratado processando %s", request.url)
    return JSONResponse(status_code=500, content={"detail": "Erro interno inesperado"})
