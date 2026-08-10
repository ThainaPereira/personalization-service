"""
Configuração do serviço

Aqui eu estou centralizando as principais configurações do serviço. A ideia é usar variáveis de ambiente para conseguir mudar caminhos e alguns comportamentos sem precisar alterar o código. Assim, o mesmo projeto pode ser usado em ambientes diferentes, como desenvolvimento, teste e produção.
"""
import os
from pathlib import Path  # Importo o Path para trabalhar com os caminhos dos arquivos e pastas

BASE_DIR = Path(__file__).resolve().parent.parent  # Pego o caminho da pasta onde esse arquivo está e volto dois níveis, para ter como referência a pasta principal do projeto

DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))# Defino onde vão ficar os arquivos de dados. Se a variável DATA_DIR estiver configurada, uso ela. Caso contrário, uso a pasta "data" dentro do projeto.
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "model")))# Defino onde ficam os arquivos relacionados ao modelo. Também posso alterar esse caminho pela variável MODEL_DIR. Se ela não existir, uso a pasta "model" do projeto.

EVENTS_PATH = DATA_DIR / "events.csv" # Defino o caminho do arquivo com os eventos dos usuários, como cliques, visualizações e compras.
PRODUCTS_PATH = DATA_DIR / "products.csv" # Defino o caminho onde está o arquivo com os produtos.
MODEL_PATH = MODEL_DIR / "model.pkl" # Defino o caminho do modelo de machine learning já treinado.
MODEL_CARD_PATH = MODEL_DIR / "model_card.json" # Defino o caminho do arquivo que contém informações sobre o modelo.


DEFAULT_RECOMMENDATION_LIMIT = int(os.getenv("DEFAULT_RECOMMENDATION_LIMIT", "10"))  # Defino quantas recomendações serão retornadas por padrão. Se não existir uma configuração diferente no ambiente, o sistema vai retornar 10 recomendações.
MAX_RECOMMENDATION_LIMIT = int(os.getenv("MAX_RECOMMENDATION_LIMIT", "50"))  # Defino o limite máximo de recomendações que podem ser solicitadas. Mesmo que alguém tente pedir mais, o máximo será 50 por padrão.

# Aqui defino se produtos que o usuário já comprou devem ser retirados das recomendações. Por padrão deixo como true, então produtos já comprados não serão recomendados novamente.
EXCLUDE_PURCHASED_DEFAULT = os.getenv("EXCLUDE_PURCHASED_DEFAULT", "true").lower() == "true"
