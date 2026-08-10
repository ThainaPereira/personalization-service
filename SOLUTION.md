# SOLUTION.md — Personalization Service

## 0. Escopo e contrato dos artefatos

Esta solução usa exclusivamente os artefatos fornecidos no case:
`data/events.csv`, `data/products.csv`, `model/model.pkl` e
`model/model_card.json`. Não há código de geração de dados nem de treino de
modelo no caminho de execução.

No startup, o serviço valida as colunas obrigatórias dos CSVs e o contrato do
artefato (`model`, `scaler` e `feature_cols`). `feature_cols` é a única fonte
de verdade para os nomes e a ordem da matriz de inferência; adicionalmente,
o número de features declarado precisa coincidir com `n_features_in_` do
scaler e do modelo quando esse metadado estiver disponível. Uma
incompatibilidade falha no boot, antes de receber tráfego.

---

## 1. Visão geral da arquitetura

```
                  ┌─────────────────────────┐
  events.csv ────▶│                          │
                  │   data_pipeline.py       │──▶ FeatureStore (em memória)
 products.csv ───▶│  (ingestão + features)   │
                  └─────────────────────────┘
                               │  (startup, uma vez)
                               ▼
                  ┌─────────────────────────┐
  model.pkl ─────▶│    model_service.py      │
                  │  (load + scoring)        │
                  └─────────────────────────┘
                               │
                               ▼
                  ┌─────────────────────────┐
                  │     recommender.py        │──▶ candidatos + ranking + cold start
                  └─────────────────────────┘
                               │
                               ▼
                  ┌─────────────────────────┐
                  │        main.py (FastAPI)  │──▶ GET /recommendations/{user_id}
                  │                            │──▶ GET /health
                  └─────────────────────────┘
```

Princípio geral: **cada módulo tem uma responsabilidade e não conhece a
próxima camada além do necessário**. `data_pipeline.py` não sabe que
existe um modelo; `model_service.py` não sabe que existe HTTP;
`recommender.py` é a única peça que conhece os dois. Isso deixa a lógica
de negócio (feature engineering, scoring, ranking, cold start) 100%
testável sem subir um servidor — só `test_api.py` de fato usa o
`TestClient`.

---

## 2. Ingestão / preparo de dados: startup step vs. job separado

O case oferece as duas opções. Optei por **rodar no startup do processo
FastAPI** (`app/main.py::lifespan`), e não como um job/script separado
antes de subir a API. Motivos:

- O volume de dados é um snapshot CSV, não um stream — não há necessidade
  de atualização incremental em tempo real; recalcular tudo do zero a cada
  restart do processo é barato (segundos, mesmo com dezenas de milhares de
  eventos) e elimina uma classe inteira de bugs de sincronização entre
  "job rodou" e "API está usando a versão certa dos dados".
- Menos peças móveis para operar: um único processo/container, sem
  storage intermediário, sem orquestrador de job, sem risco de a API subir
  com um cache de features desatualizado ou ausente.
- A lógica de ingestão (`app/data_pipeline.py`) é **desacoplada** de onde
  ela roda — são funções puras que recebem paths e devolvem estruturas em
  memória. Incluí `scripts/build_features.py` justamente para mostrar que,
  se o volume crescer, a mesma lógica pode virar um job batch (Airflow/cron)
  que persiste o resultado (parquet, Redis, Feast) e a API passa a só
  *ler* — sem recalcular nada no boot. Essa migração não exigiria reescrever
  a feature engineering, só trocar a chamada em `lifespan()` por uma leitura
  do cache.
- Trade-off assumido: o startup fica mais lento conforme os dados crescem, e
  cada novo pod/réplica recalcula tudo de novo (redundante). Para o escopo
  do case isso é aceitável; é exatamente o gatilho que justificaria migrar
  para job separado + feature store compartilhado em produção real (seção 8).

---

## 3. Feature engineering

### 3.1 `interactions` (por par usuário-produto)

Definição do model card: "número de interações do usuário com o produto".
Interpretação: é uma feature **por par (user_id, product_id)**, não por
usuário — implementei como contagem de **todas** as linhas de
`events.csv` para aquele par, sem distinguir `event_type`
(`build_interaction_counts` em `data_pipeline.py`).

Isso tem uma implicação importante no ranking: como cada candidato é
pontuado com o `interactions` daquele usuário *especificamente com aquele
produto*, produtos nunca vistos pelo usuário sempre entram com
`interactions=0`. O modelo, portanto, tende a favorecer fortemente
produtos com que o usuário já interagiu bastante (padrão esperado de um
modelo de propensão de compra — reforça intenção já demonstrada) sobre
descoberta de itens totalmente novos. Documentando isso explicitamente
porque é uma característica do modelo recebido, não um bug do serving —
mas é o tipo de coisa que eu discutiria com o time de produto antes de
lançar (ex: reservar um % dos slots para exploração/novidade).

### 3.2 `price`, `avg_rating`, `popularity_score`

Vêm diretamente de `products.csv`, sem transformação — só limpeza
defensiva (dedupe de `product_id`, imputação de mediana em valores
ausentes, ver `load_products`).

### 3.3 `user_affinity_match` — a feature derivada

Esta é a feature que exige interpretação, então documento a decisão em
detalhe (o próprio model card autoriza pequenas variações desde que
documentadas).

**Definição de referência** (model card): categoria de maior afinidade de
um usuário = categoria com maior número de interações, considerando
*todas* as linhas de `events.csv` daquele usuário, via join com
`products.csv` por `product_id`.

**Implementei exatamente essa definição como default** (`build_user_affinity`):
conta ocorrências por `(user_id, category)` considerando todos os
`event_type`, sem peso diferenciado.

**Decisão de desempate (variação documentada):** o model card deixa o
critério de desempate em aberto. Quando dois ou mais categorias empatam no
número de interações de um usuário, desempato pela categoria com a
**interação mais recente**. Justificativa: interesse recente tende a ser
um sinal mais acionável para personalização do que um critério arbitrário
(ex: ordem alfabética), e o critério continua 100% determinístico e
reproduzível — dado o mesmo `events.csv`, sempre produz o mesmo resultado.

**Alternativas consideradas e descartadas** (por ora):
- *Ponderar por `event_type`* (ex: `purchase` valendo mais que `view` na
  contagem de afinidade): provavelmente um sinal mais rico (comprar em uma
  categoria é um sinal de afinidade mais forte que só visualizar), mas
  mudaria a semântica da feature em relação à definição literal do model
  card ("contando ocorrências", sem menção a peso). Preferi manter fidelidade
  à definição de referência no default, e deixo isso registrado como
  melhoria natural de v2 caso o time queira testar o impacto isoladamente.
- *Considerar só `purchase`* (sugestão do próprio model card como
  variação aceitável): descartada porque a maioria dos usuários tem poucas
  ou nenhuma compra no histórico — usar só `purchase` deixaria
  `user_affinity_match` indefinido (equivalente a cold start) para uma
  fatia grande da base, desperdiçando sinal de `view`/`click`/`add_to_cart`
  que já existe.

### 3.4 Ordem das features: nunca hardcoded

`model_service.py::FEATURE_BUILDERS` é um dict `{nome_da_feature: função
que a calcula}`. A matriz final é montada lendo `artifact["feature_cols"]`
do próprio `.pkl` e reindexando as colunas nessa ordem
(`build_feature_matrix`). Se o modelo for re-treinado amanhã com uma
ordem de colunas diferente, ou com uma feature a mais que já tenha builder
implementado, **nenhuma linha deste serviço precisa mudar** — só o
`.pkl` é trocado. Isso evita a classe de bug mais comum (e mais silenciosa)
em serving de modelo: mismatch entre a ordem de treino e a ordem de
inferência, que não quebra com erro nenhum — só produz scores errados.

---

 

### `GET /health`
Retorna status, nome/versão do modelo carregado (lidos do
`model_card.json`) e contagem de produtos/usuários conhecidos. Serve tanto
para o `HEALTHCHECK` do Docker quanto para debugging rápido ("o serviço
subiu com os dados certos?").

### `GET /recommendations/{user_id}?limit=10&exclude_purchased=true`

- **`limit`** (default 10, máx 50): quantos itens retornar. Validado via
  `Query(..., ge=1, le=MAX)` — o FastAPI já devolve 422 automaticamente
  fora do range, sem código extra.
- **`exclude_purchased`** (default `true`): remove do ranking produtos que
  o usuário já comprou. Decisão de produto, não só técnica: recomendar
  recompra de algo que o usuário claramente já comprou geralmente não
  agrega valor (para a maioria de categorias de e-commerce), enquanto
  produtos só vistos/clicados/adicionados ao carrinho (sem compra)
  continuam candidatos válidos — é reengajamento legítimo (ex:
  recuperação de carrinho abandonado). Exposto como query param, não como
  regra fixa, porque times de produto diferentes (ex: grocery/recompra
  recorrente vs. moda) podem querer o oposto.
- **Ranking**: o score do modelo (`predict_proba` da classe positiva) é a
  única base de ordenação — não apliquei nenhum boost/re-ranking
  adicional por regra de negócio, para manter o serving fiel ao que o
  modelo aprendeu (qualquer re-ranking de negócio eu trataria como uma
  camada explícita e separada, não escondida dentro do ranking "puro").
- **Resposta 200, nunca 404, para usuário desconhecido**: cold start não é
  um erro, é um caso de uso esperado do sistema (ver seção 5). Retornar
  404 forçaria todo cliente da API a tratar "usuário novo" como exceção,
  quando é o caminho mais comum para usuários recém-cadastrados.
- **`user_id` vazio/só espaços → 422**: validação de input básica antes de
  tocar no feature store.
- **Erros não tratados → 500 com corpo JSON genérico** (`exception_handler`
  global), nunca stack trace vazando pro cliente.

---

## 5. Estratégia de cold start

**A decisão central deste case — e a que eu revisei durante o
desenvolvimento.** Vale registrar as duas versões, porque o motivo da
mudança é tão relevante quanto a decisão final.

### 5.1 Primeira versão (revisada — mantida aqui só como histórico)

Minha primeira abordagem foi deixar o próprio modelo treinado lidar com o
cold start: com `interactions=0` e `user_affinity_match=0` para todo
candidato (sem histórico, ninguém "bate" com afinidade nenhuma), o score
do `LogisticRegression` passaria a ser guiado só por
`price`/`avg_rating`/`popularity_score` — uma degradação natural para
"ranqueie por qualidade/popularidade", sem precisar de um segundo
pipeline de regras.

### 5.2 Por que essa versão foi descartada

Duas falhas na justificativa, não só uma questão de estilo:

1. **Conflação semântica.** O model card diz explicitamente que
   `interactions` e `user_affinity_match` **não são calculáveis** para
   cold start — não que "valem zero". Tratar "não calculável" como
   "zero" é uma escolha interpretativa que eu fiz sem justificá-la, e
   escondida dentro do mesmo código que serve usuários com histórico —
   exatamente o tipo de decisão que o model card pede pra deixar visível
   e documentada.
2. **Dependência não verificável.** O argumento inteiro assumia que os
   coeficientes reais de `price`/`avg_rating`/`popularity_score` no
   `.pkl` real produzem uma ordenação sensata quando extraídos do
   contexto conjunto de features em que o modelo foi treinado — uma
   suposição que não deve ser adotada sem validação offline e experimento
   controlado.
   Se o modelo real tivesse, por exemplo, um coeficiente de `price`
   positivo por alguma correlação espúria do dataset de treino, o cold
   start passaria a recomendar os itens mais caros do catálogo pra todo
   usuário novo — silenciosamente, sem nenhum teste capaz de pegar isso,
   porque não havia caminho de código isolado pra esse regime.

### 5.3 Versão atual: função explícita, desacoplada do modelo

`app/recommender.py::cold_start_score` — não usa o modelo de propensão.
Ranking por média de `avg_rating` normalizado (min-max dentro do conjunto
de candidatos) e `popularity_score` (já 0-1), pesos iguais.
`price` foi deliberadamente **excluído**: não existe uma relação
universal e monotônica entre preço e "boa recomendação para alguém que
não conhecemos nada" — incluir teria sido embutir outra suposição de
direção não testada, o mesmo erro de novo.

Vantagens sobre a v1:
- **Testável isoladamente** (`test_cold_start_score_*` em
  `tests/test_features.py`) sem depender do `.pkl` — a lógica é auditável
  por leitura, não uma propriedade emergente do modelo.
- **Observável**: a resposta da API expõe `"ranking_strategy":
  "cold_start_popularity" | "model"`, não só o boolean `cold_start` — dá
  pra monitorar/alertar sobre os dois caminhos separadamente em produção.
- **Superfície própria para regra de negócio futura** (ex: "nunca
  recomendar o item mais caro pro primeiro contato") sem tocar no
  caminho personalizado.

Trade-off honesto desta versão: os pesos (0.5/0.5) são um ponto de
partida razoável, não calibrado — seria o primeiro candidato a A/B test
assim que houvesse tráfego real de usuários novos. E abrir mão do sinal
de `price` significa que dois produtos com rating/popularidade
parecidos, mas preços muito diferentes, empatam no fallback — aceitável
para o escopo do case, mas registrado aqui como limitação conhecida.

---

## 6. Edge cases tratados

| Caso | Tratamento |
|---|---|
| `user_id` não existe em `events.csv` | Cold start (seção 5), HTTP 200, `cold_start: true`, `ranking_strategy: "cold_start_popularity"` |
| `user_id` vazio/só espaços | HTTP 422 |
| `limit` fora do range `[1, 50]` | HTTP 422 (validação do FastAPI) |
| `product_id` em `events.csv` que não existe em `products.csv` | Linha descartada na ingestão, com warning logado (`load_events`) |
| `event_type` fora do vocabulário esperado | Linha descartada, com warning |
| `timestamp` inválido/não parseável | Linha descartada, com warning |
| `product_id` duplicado em `products.csv` | Mantém a última ocorrência, warning |
| `price`/`avg_rating`/`popularity_score` ausente ou não numérico | Convertido para nulo e imputado com a mediana; se não houver nenhum número válido, o startup falha |
| Empate na categoria de afinidade | Desempate por interação mais recente (seção 3.3) |
| Catálogo de candidatos vazio (ex: usuário já comprou tudo e `exclude_purchased=true`) | Retorna lista vazia, `count: 0`, sem erro |
| `model.pkl` sem as chaves esperadas (`model`/`scaler`/`feature_cols`) | Falha no startup com erro explícito (`ModelArtifactError`), não falha silenciosamente em runtime |
| `feature_cols` do `.pkl` inclui uma feature sem builder implementado | Mesma coisa — falha rápido no startup, não no meio de um request |
| Quantidade de `feature_cols` incompatível com scaler ou modelo | Falha no startup com mensagem explícita de incompatibilidade de contrato |
| Feature inválida ou score não finito na inferência | Erro é registrado e a API devolve 503, em vez de 500 genérico |
| Exceção não tratada em qualquer request | HTTP 500 com corpo JSON genérico, stack trace só no log do servidor |

---

## 7. Testes

- **`tests/test_features.py`** — testa a lógica de feature engineering
  isoladamente (sem subir API): contagem de interações, cálculo de
  afinidade (incluindo o caso de desempate), conjunto de produtos
  comprados. Usa um dataset pequeno e construído à mão onde o resultado
  esperado é verificável manualmente.
- **`tests/test_api.py`** — testes de contrato via `TestClient`: health
  check, ranking ordenado por score, exclusão de produtos comprados
  (default e override via query param), cold start (200 + flag),
  validação de `limit` e `user_id`.
- **`tests/conftest.py`** — fixtures determinísticas (seed fixo, dataset
  minúsculo e conhecido) tanto para os testes de feature engineering
  quanto para subir uma instância da API apontando para dados/modelo de
  teste isolados (via `DATA_DIR`/`MODEL_DIR` temporários) — os testes
  **não dependem** dos artefatos entregues em `data/`/`model/`; assim,
  exercitam o contrato da aplicação sem modificar os arquivos do case.

A validação de entrega inclui `python -m pytest -v`, `GET /health` e ao menos
uma recomendação para um usuário presente em `events.csv` após recriar a imagem.

O que eu adicionaria com mais tempo: teste de carga/latência simples
(quantos ms para escorar o catálogo inteiro num request), e um teste de
regressão comparando o score do modelo real para um usuário conhecido
contra um valor "golden" fixado — só possível com o `model.pkl` real.

---

## 8. Escalabilidade e produção (próximos passos)

Fora do escopo do case, mas o tipo de decisão que eu levantaria antes de
um lançamento real:

- **Feature store real**: migrar `build_feature_store` de "roda no
  startup, em memória" para um job batch (Airflow/cron) que escreve em
  Redis/DynamoDB/Feast, e a API só lê por `user_id` — remove o custo de
  recomputar tudo a cada deploy/restart e permite múltiplas réplicas sem
  redundância.
- **Scoring em escala**: hoje a API pontua o catálogo inteiro por request
  (`O(nº produtos)`, mas vetorizado via numpy/sklearn — rápido para
  catálogos de centenas/poucos milhares de itens). Para catálogos muito
  maiores, eu introduziria uma etapa de geração de candidatos antes do
  scoring (ex: só categorias que o usuário já interagiu + top popular
  geral), em vez de pontuar tudo.
- **Versionamento e compatibilidade do modelo**: `pickle` amarra o
  serving à versão exata do scikit-learn usada no treino — um mismatch de
  versão pode falhar silenciosamente ou até rodar com resultado diferente
  do esperado. Inspecionei o artefato entregue, que informa ter sido
  serializado com scikit-learn 1.8.0; por isso `requirements.txt` fixa
  exatamente essa versão. Num cenário de retrain recorrente, eu migraria para um formato
  mais portável (ONNX/skops) ou passaria a validar no CI que o
  `model.pkl` novo carrega e produz outputs num range esperado antes do
  deploy.
- **Observabilidade**: hoje só há logs estruturados de warnings de dados
  sujos. Em produção eu adicionaria métricas (latência p50/p99 do
  `/recommendations`, taxa de cold start, distribuição de scores) e
  alertas se a taxa de cold start subir de forma anômala (sinal de algo
  quebrado na ingestão de eventos, não só usuários novos).
- **A/B testing e re-ranking de negócio**: qualquer regra de negócio
  (diversidade de categoria, boost de produtos patrocinados, etc.) eu
  implementaria como uma camada explícita *depois* do ranking por modelo
  — nunca misturada dentro do cálculo de score — para conseguir medir o
  impacto de cada regra isoladamente.

---

## 9. Resumo das suposições/interpretações assumidas

1. `interactions` é uma feature por par (user, product), contando todos
   os `event_type` sem peso diferenciado.
2. `user_affinity_match` segue a definição de referência do model card
   (contagem de todos os eventos por categoria), com desempate por
   interação mais recente.
3. Produtos já comprados pelo usuário são excluídos do ranking por
   padrão, mas isso é configurável via query param.
4. Usuário desconhecido não é um erro (HTTP 404) — é tratado como cold
   start (HTTP 200 + flag `cold_start` + `ranking_strategy`), com uma
   função de ranking explícita e desacoplada do modelo de propensão
   (`cold_start_score`), já que `interactions`/`user_affinity_match` não
   são calculáveis nesse regime — não "iguais a zero" (decisão revisada,
   seção 5.2).
5. O score do modelo é a única base de ranking — nenhum re-ranking de
   negócio foi aplicado, por não ter sido pedido no escopo.
6. Dados de entrada "sujos" (tipo de evento inválido, produto órfão,
   timestamp inválido, preço/rating ausente) são tratados de forma
   defensiva na ingestão — descartados/imputados com log — em vez de
   derrubar o serviço.

---

## 10. Correção após a troca pelos artefatos do case

### Diagnóstico

O gerador removido não era chamado por `main.py`, pelo Dockerfile nem pelo
Compose; portanto, sua mera presença não explicava uma falha em runtime. A
inspeção do `model.pkl` identificou que ele foi serializado por
scikit-learn **1.8.0**, enquanto `requirements.txt` fixava 1.5.2. Como
`pickle` não oferece compatibilidade estável entre versões de estimadores
scikit-learn, esse desalinhamento era um risco direto de erro durante
`transform`/`predict_proba` — e também de resultados incorretos mesmo quando
a carga não falha.

Além disso, o `/health` da instância que falhava reportava contagens diferentes
das disponíveis no diretório de trabalho. Como os artefatos são copiados na
construção da imagem, isso indica imagem antiga ou build realizado em outro
diretório; apenas reiniciar o container não atualiza os CSVs e o `.pkl`.

### Decisões implementadas

1. Removi `scripts/generate_synthetic_data.py` e todas as instruções ou
   referências a dados/modelos sintéticos. O único script restante é
   `build_features.py`, que somente processa os CSVs reais já existentes.
2. Fixei `scikit-learn==1.8.0`, a versão declarada dentro do `model.pkl` atual.
   Esta dependência deve ser alterada junto com um novo artefato caso ele seja
   gerado por outra versão.
3. Transformei `product_id`, `user_id`, `category` e `event_type` em texto
   normalizado na ingestão. Isso preserva chaves como `"00042"` e evita
   falhas silenciosas no join entre eventos e catálogo. Colunas numéricas são
   convertidas explicitamente antes da imputação.
4. Adicionei validações fail-fast do contrato do modelo: features vazias ou
   duplicadas, builders ausentes e discrepância de dimensionalidade entre
   `feature_cols`, scaler e modelo fazem o processo falhar no startup.
5. Durante o scoring, valores não finitos ou erros de contrato retornam 503 e
   são registrados com stack trace. Isso diferencia indisponibilidade do
   modelo de erro do cliente e evita o 500 genérico sem diagnóstico.
6. Atualizei o README com o procedimento operacional obrigatório:
   `docker compose down` seguido de `docker compose up --build --force-recreate`,
   e a verificação de `/health` antes da recomendação.

### Evidência de validação

- `python -m pytest -q -p no:cacheprovider --basetemp C:\\tmp\\personalization-service-pytest`:
  **17 passed**.
- Requisição de integração para `GET /recommendations/u_0231`: HTTP 200,
  `ranking_strategy: "model"` e 10 recomendações ordenadas.
- Inspeção do artefato atual: cinco features esperadas pelo modelo e pelo
  scaler, e classes `[0, 1]`; portanto a coluna de probabilidade positiva é
  selecionada explicitamente pela classe `1`, não por uma posição assumida.
