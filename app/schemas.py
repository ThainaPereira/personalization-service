"""
Modelos de resposta da API

Aqui eu estou criando os modelos que definem como os dados da API devem ser estruturados. Estou usando o Pydantic para validar os dados e garantir que cada resposta tenha os campos e tipos esperados.
"""

from pydantic import BaseModel, ConfigDict, Field

# Crio o modelo que representa um produto recomendado. Aqui defino quais informações cada recomendação deve ter.
class RecommendationItem(BaseModel):
    product_id: str  # Identificador do produto
    category: str # Categoria à qual o produto pertence
    score: float = Field(..., description="P(compra) prevista pelo modelo, 0-1") # Score calculado pelo modelo, indicando a probabilidade prevista de o usuário comprar esse produto # O valor esperado fica entre 0 e 1
    price: float  # Preço do produto
    avg_rating: float # Nota média que o produto recebeu

# Crio o modelo que representa a resposta completa de uma recomendação para um usuário
class RecommendationResponse(BaseModel):
    user_id: str # Identificador do usuário que recebeu as recomendações
    cold_start: bool = Field(..., description="True se o usuário não tem histórico em events.csv") # Indica se o usuário não possui histórico de eventos. True significa que o sistema está tratando o usuário como um usuário de cold start.

    # Indica qual estratégia foi utilizada para gerar as recomendações.
    # "model" significa que foi usado o modelo de propensão de compra.
    # "cold_start_popularity" significa que o usuário não possui histórico e foram usadas recomendações por popularidade.
    ranking_strategy: str = Field(
        ..., description="'model' (propensão de compra) ou 'cold_start_popularity' (usuário sem histórico)"
    )
    count: int  # Quantidade total de recomendações retornadas
    recommendations: list[RecommendationItem] # Lista contendo os produtos recomendados. Cada item dessa lista segue o modelo RecommendationItem.


class HealthResponse(BaseModel):  # Crio o modelo usado para representar a resposta do endpoint de health check da aplicação
    model_config = ConfigDict(protected_namespaces=())  # Permito que o Pydantic utilize o nome "model_*" sem tratar esses campos como parte de um namespace protegido.

    status: str # Indica o estado atual da aplicação
    model_name: str # Nome do modelo de machine learning
    model_version: str # Versão do modelo que está sendo utilizada
    products_loaded: int # Quantidade de produtos que foram carregados pelo sistema
    known_users: int # Quantidade de usuários conhecidos pelo sistema


class ErrorResponse(BaseModel): # Crio o modelo usado para representar uma resposta de erro
    detail: str # Aqui armazeno a mensagem explicando o erro que aconteceu
