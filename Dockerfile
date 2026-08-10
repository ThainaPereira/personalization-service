# Python 3.12 slim: exigência do case (sklearn + serving precisam de >=3.12)
FROM python:3.12-slim

WORKDIR /srv

# Instala dependências primeiro (camada cacheável, separada do código da
# aplicação — evita reinstalar tudo a cada mudança em app/*.py)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código da aplicação + dados + modelo
COPY app/ ./app/
COPY data/ ./data/
COPY model/ ./model/

# Usuário não-root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Healthcheck do próprio container, reaproveitando o endpoint /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
