# Personalization Service

Esse projeto é um serviço (uma API — um "programa" que fica ligado
esperando pedidos pela internet) que recomenda produtos pra cada
usuário, usando o modelo de machine learning que veio pronto no case.

O "porquê" de cada decisão (de negócio e de código) está explicado com
calma no [SOLUTION.md](./SOLUTION.md). Se você quer entender o raciocínio
por trás das escolhas, comece por lá — esse README aqui é só o "manual de
como ligar o carro".

## Arquivos que o projeto precisa pra funcionar

Antes de rodar, a pasta precisa ter os arquivos originais do case — a
gente não gera nem treina nada aqui dentro, só usa o que já veio pronto:

```
data/events.csv
data/products.csv
model/model.pkl
model/model_card.json
```

Quando o serviço liga, ele confere sozinho se esses arquivos estão OK
(se as colunas esperadas existem nos CSVs, se o modelo tem as três partes
que ele precisa pra funcionar). Se faltar alguma coisa ou vier
incompatível, o serviço avisa qual é o problema e **não liga** — em vez
de ligar quebrado e só dar erro depois, num momento pior.

## Como rodar na sua máquina (sem Docker)

Precisa ter o Python 3.12 (ou mais novo) instalado.

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

Depois de rodar isso, dá pra ver e testar os endpoints (as "portas" da
API) direto pelo navegador em: <http://localhost:8000/docs>

## Como rodar com Docker

Se você trocar qualquer CSV ou o `model.pkl`, é importante **reconstruir
a imagem inteira do zero** — só reiniciar o container não é suficiente.
Isso acontece porque o Docker guarda uma cópia "congelada" dos arquivos
de quando a imagem foi criada da última vez; trocar o arquivo na sua
pasta não atualiza essa cópia sozinho.

```bash
docker compose down
docker compose up --build --force-recreate
```

Depois que subir, vale conferir se carregou tudo certinho antes de testar
uma recomendação de verdade:

```bash
curl http://localhost:8000/health
curl "http://localhost:8000/recommendations/u_0231?limit=10"
```

O `/health` mostra quantos produtos e usuários foram carregados. Se esse
número não bater com o que você sabe que tem nos seus CSVs atuais, é
sinal de que o container ainda está rodando uma versão antiga — provável
esquecimento de reconstruir a imagem depois de trocar os arquivos.

## Rodando os testes

```bash
python -m pytest -v
```

Os testes usam uma base de dados bem pequena e criada só pra teste — eles
não leem nem mexem nos arquivos reais do case, então continuam
funcionando mesmo se esses arquivos mudarem.

## Os dois endpoints (as "portas" da API)

| Onde | O que faz |
|---|---|
| `GET /health` | Um "checkup" — confirma que o serviço está no ar e mostra qual modelo/dados ele carregou |
| `GET /recommendations/{user_id}?limit=10&exclude_purchased=true` | Devolve a lista de produtos recomendados pra aquele usuário, ordenada da maior nota pra menor |

## Como os arquivos do projeto estão organizados

```
app/
  main.py            # onde a API "liga" e onde ficam os endpoints
  config.py          # configurações do serviço (ex: quantas recomendações mostrar por padrão)
  data_pipeline.py   # lê os CSVs e calcula as features (interactions, user_affinity_match, etc.)
  model_service.py   # carrega o model.pkl e calcula os scores
  recommender.py     # decide os candidatos, monta o ranking final e trata o cold start
  schemas.py         # define o "formato" das respostas que a API devolve
scripts/
  build_features.py  # script separado — alternativa pra rodar o cálculo de features fora da API, se um dia for preciso
tests/                # testes automáticos, tanto do cálculo de features quanto da API
```
 