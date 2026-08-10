"""
Pipeline de dados

Aqui eu estou cuidando da leitura, limpeza e preparação dos dados que serão usados pelo sistema de recomendação.

O arquivo trabalha principalmente com dois CSVs: products.csv, que contém os produtos, e events.csv, que contém as interações dos usuários.

Depois de limpar esses dados, eu organizo as informações em memória para que o sistema consiga consultar rapidamente as interações, afinidades e compras de cada usuário.

"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd


# Configuro o logger para conseguir acompanhar avisos e problemas # durante o carregamento e tratamento dos dados.
logger = logging.getLogger("personalization_service.data_pipeline")

# Defino os tipos de eventos que são considerados válidos pelo sistema.
VALID_EVENT_TYPES = {"view", "click", "add_to_cart", "purchase"}
# Defino as colunas obrigatórias que preciso encontrar no products.csv.
REQUIRED_PRODUCT_COLUMNS = {"product_id", "category", "price", "avg_rating", "popularity_score"}
# Defino as colunas obrigatórias que preciso encontrar no events.csv.
REQUIRED_EVENT_COLUMNS = {"user_id", "product_id", "event_type", "timestamp"}

# Carregamento dos produtos
def load_products(path) -> pd.DataFrame:
    """
    Carrega o products.csv e faz uma limpeza básica dos dados.

    """

    df = pd.read_csv(path)
    missing_cols = REQUIRED_PRODUCT_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"products.csv sem colunas obrigatórias: {missing_cols}")

# Transformo os IDs e categorias em texto e removo espaços extras. Isso evita problemas na hora de relacionar os dados.
    for col in ("product_id", "category"):
        df[col] = df[col].astype("string").str.strip()

# Procuro produtos que não possuem product_id. Como não consigo identificar esses produtos, descarto essas linhas.
    empty_keys = df["product_id"].isna() | df["product_id"].eq("")
    if empty_keys.any():
        logger.warning("products.csv: %d linhas sem product_id, descartando", int(empty_keys.sum()))
        df = df[~empty_keys].copy()

# Verifico se existem produtos duplicados. Se houver, mantenho a última ocorrência.
    dup_count = df["product_id"].duplicated().sum()
    if dup_count:
        logger.warning("products.csv: %d product_id duplicados, mantendo a última linha", dup_count)
        df = df.drop_duplicates(subset="product_id", keep="last")

# O CSV pode trazer uma célula vazia ou texto acidental. Ambos viram NaN para receber o mesmo tratamento de imputação abaixo.
    for col in ("price", "avg_rating", "popularity_score"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
        n_missing = df[col].isna().sum()
        if n_missing:
            median = df[col].median()
            if pd.isna(median):
                raise ValueError(
                    f"products.csv: coluna numérica '{col}' não possui nenhum valor válido"
                )
            logger.warning("products.csv: %d valores ausentes em '%s', imputando mediana=%.3f", n_missing, col, median)
            df[col] = df[col].fillna(median)

# Retorno o DataFrame já limpo e com o índice reorganizado.
    return df.reset_index(drop=True)

# Carregamento dos eventos
def load_events(path, known_product_ids: set[str] | None = None) -> pd.DataFrame:
    """
    Carrega o events.csv e remove registros inválidos.
    """
    df = pd.read_csv(path)
    missing_cols = REQUIRED_EVENT_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"events.csv sem colunas obrigatórias: {missing_cols}")

# Transformo os campos principais em texto e removo espaços extras.
    for col in ("user_id", "product_id", "event_type"):
        df[col] = df[col].astype("string").str.strip()

# Removo eventos que não possuem usuário ou produto.
    empty_keys = df["user_id"].isna() | df["user_id"].eq("") | df["product_id"].isna() | df["product_id"].eq("")
    if empty_keys.any():
        logger.warning("events.csv: %d linhas sem user_id ou product_id, descartando", int(empty_keys.sum()))
        df = df[~empty_keys].copy()

# Converto o timestamp para o formato de data/hora. Valores inválidos são transformados em NaN.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    bad_ts = df["timestamp"].isna().sum() # Removo eventos que possuem uma data inválida.
    if bad_ts:
        logger.warning("events.csv: %d linhas com timestamp inválido, descartando", bad_ts)
        df = df.dropna(subset=["timestamp"])

# Verifico se o tipo de evento é válido. Eventos desconhecidos são descartados.
    bad_type = ~df["event_type"].isin(VALID_EVENT_TYPES)
    if bad_type.any():
        logger.warning("events.csv: %d linhas com event_type inválido, descartando", int(bad_type.sum()))
        df = df[~bad_type]

# Se eu tiver a lista de produtos conhecidos, removo eventos que apontam para produtos inexistentes.
    if known_product_ids is not None:
        unknown_product = ~df["product_id"].isin(known_product_ids)
        if unknown_product.any():
            logger.warning(
                "events.csv: %d linhas referenciam product_id fora de products.csv, descartando",
                int(unknown_product.sum()),
            )
            df = df[~unknown_product]

    return df.reset_index(drop=True)

# Contagem de interações
def build_interaction_counts(events_df: pd.DataFrame) -> dict[tuple[str, str], int]:
    """
    Conta quantas vezes cada usuário interagiu com cada produto.

    """

    # Agrupo os eventos por usuário e produto e conto as ocorrências.
    counts = events_df.groupby(["user_id", "product_id"]).size()
    # Transformo o resultado em um dicionário para facilitar consultas rápidas durante a geração das recomendações.
    return {(u, p): int(c) for (u, p), c in counts.items()}

# Afinidade do usuário
def build_user_affinity(events_df: pd.DataFrame, products_df: pd.DataFrame) -> dict[str, str]:
    """
    Descobre qual categoria tem maior afinidade para cada usuário.

    """
    # Junto os eventos com os produtos para descobrir a categoria de cada produto que o usuário acessou.
    merged = events_df.merge(
        products_df[["product_id", "category"]], on="product_id", how="inner"
    )
    # Se não houver dados depois do relacionamento, retorno um dicionário vazio.
    if merged.empty:
        return {}

# Agrupo por usuário e categoria. Também guardo a quantidade de interações e a data da interação mais recente.
    grouped = (
        merged.groupby(["user_id", "category"])
        .agg(count=("product_id", "size"), last_ts=("timestamp", "max"))
        .reset_index()
    )
    grouped = grouped.sort_values(["user_id", "count", "last_ts"], ascending=[True, False, False])
# Pego a primeira categoria de cada usuário.
    top = grouped.groupby("user_id").first()
    return top["category"].to_dict()

# Produtos já comprados
def build_purchased_sets(events_df: pd.DataFrame) -> dict[str, set[str]]:
    """
    Cria uma lista dos produtos que cada usuário já comprou.

    """
    # Filtro somente os eventos que representam uma compra.
    purchases = events_df[events_df["event_type"] == "purchase"]
    # Agrupo as compras por usuário e guardo os produtos em um set.
    # Isso facilita verificar rapidamente se um produto já foi comprado.
    return purchases.groupby("user_id")["product_id"].apply(set).to_dict()

# FeatureStore
@dataclass
class FeatureStore:
    """
    Estrutura que mantém em memória os dados preparados que serão utilizados pelo sistema de recomendação.

    """

    products_df: pd.DataFrame # DataFrame com os produtos disponíveis.
    interaction_counts: dict[tuple[str, str], int] = field(default_factory=dict)  # Quantidade de interações entre usuários e produtos.
    user_affinity: dict[str, str] = field(default_factory=dict) # Categoria com maior afinidade de cada usuário.
    purchased_by_user: dict[str, set[str]] = field(default_factory=dict) # Produtos que cada usuário já comprou.
    known_users: set[str] = field(default_factory=set) # Conjunto com todos os usuários conhecidos.

# Verifico se determinado usuário existe na base.
    def is_known_user(self, user_id: str) -> bool:
        return user_id in self.known_users

# Retorno o número de interações de um usuário com um produto. Se não existir nenhuma interação, retorno 0.
    def interactions(self, user_id: str, product_id: str) -> int:
        return self.interaction_counts.get((user_id, product_id), 0)

# Retorno a categoria com maior afinidade do usuário. Se não houver informação, retorno None.
    def affinity_category(self, user_id: str) -> str | None:
        return self.user_affinity.get(user_id)

# Retorno os produtos que o usuário já comprou. Se não houver compras, retorno um conjunto vazio.
    def purchased_products(self, user_id: str) -> set[str]:
        return self.purchased_by_user.get(user_id, set())

# Construção do FeatureStore
def build_feature_store(events_path, products_path) -> FeatureStore:
    """
    Junta todas as etapas anteriores e cria o FeatureStore final.

    """
    products_df = load_products(products_path) # Primeiro carrego e limpo os produtos.
    # Depois carrego os eventos.
    # Também passo os IDs dos produtos válidos para descartar
    # eventos que apontem para produtos inexistentes.
    events_df = load_events(events_path, known_product_ids=set(products_df["product_id"]))

# Finalmente monto o FeatureStore com todas as informações que serão usadas posteriormente pelo sistema de recomendação.
    return FeatureStore(
        products_df=products_df,
        interaction_counts=build_interaction_counts(events_df), # Quantidade de interações por usuário/produto
        user_affinity=build_user_affinity(events_df, products_df), # Categoria de maior afinidade de cada usuário
        purchased_by_user=build_purchased_sets(events_df), # Produtos que cada usuário já comprou
        known_users=set(events_df["user_id"].unique()), # Lista de usuários conhecidos
    )
