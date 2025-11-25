# Sistema de Recomendação com Machine Learning

Um sistema completo de recomendação de filmes desenvolvido em Python, utilizando técnicas de Machine Learning como filtragem colaborativa e filtragem baseada em conteúdo. O sistema é fornecido como uma API REST construída com FastAPI e pode ser facilmente containerizado com Docker.

## Características Principais

O sistema implementa as seguintes funcionalidades:

**Modelos de Recomendação:** O projeto inclui três abordagens complementares para gerar recomendações. A filtragem colaborativa utiliza decomposição em valores singulares (SVD) para identificar padrões nas avaliações de usuários. A filtragem baseada em conteúdo analisa características dos filmes (gêneros) para encontrar similaridades. O modelo híbrido combina ambas as abordagens com pesos configuráveis para aproveitar os benefícios de cada técnica.

**API REST Completa:** A aplicação expõe endpoints para gerenciar usuários, filmes e avaliações. Inclui funcionalidades para obter recomendações personalizadas e avaliar a qualidade do modelo através de métricas padronizadas.

**Avaliação de Modelos:** O sistema implementa métricas de avaliação como Precision@K, Recall@K, F-Measure e Mean Average Precision para validar a qualidade das recomendações. Também inclui análise de clustering para avaliar a estrutura dos dados.

**Containerização:** A aplicação está completamente containerizada com Docker, facilitando a implantação em qualquer ambiente.

## Requisitos

Para executar o sistema localmente, você precisará de:

- Python 3.11 ou superior
- Docker e Docker Compose (para containerização)
- pip (gerenciador de pacotes Python)

## Instalação

### Instalação Local

1. Clone ou extraia o repositório:

```bash
cd sistema_recomendacao
```

2. Crie um ambiente virtual (recomendado):

```bash
python3 -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Treine o modelo:

```bash
python train_model.py
```

Este comando irá baixar o dataset MovieLens 100K, processar os dados e treinar o modelo híbrido. O modelo será salvo em `models/hybrid_model.pkl`.

5. Inicie a API:

```bash
python app.py
```

A API estará disponível em `http://localhost:8000`.

### Instalação com Docker

1. Certifique-se de que Docker e Docker Compose estão instalados:

```bash
docker --version
docker-compose --version
```

2. Construa e inicie os containers:

```bash
docker-compose up --build
```

A API estará disponível em `http://localhost:8000`.

## Estrutura do Projeto

```
sistema_recomendacao/
├── recommendation_system/          # Pacote principal
│   ├── __init__.py
│   ├── data_loader.py             # Carregamento e processamento de dados
│   ├── models.py                  # Modelos de recomendação
│   └── evaluation.py              # Métricas de avaliação
├── tests/                         # Testes unitários
│   └── test_models.py
├── data/                          # Diretório para dados (criado automaticamente)
├── models/                        # Diretório para modelos treinados
├── app.py                         # Aplicação FastAPI
├── train_model.py                 # Script de treinamento
├── requirements.txt               # Dependências Python
├── Dockerfile                     # Configuração Docker
├── docker-compose.yml             # Orquestração Docker
└── README.md                      # Este arquivo
```

## Uso da API

### Documentação Interativa

Após iniciar a aplicação, acesse a documentação interativa em:

- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

### Endpoints Principais

**Verificar Saúde da Aplicação:**

```bash
curl http://localhost:8000/health
```

**Obter Estatísticas do Modelo:**

```bash
curl http://localhost:8000/stats
```

**Criar um Novo Usuário:**

```bash
curl -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1001,
    "name": "João Silva",
    "age": 30,
    "gender": "M"
  }'
```

**Criar um Novo Filme:**

```bash
curl -X POST http://localhost:8000/movies \
  -H "Content-Type: application/json" \
  -d '{
    "movie_id": 1001,
    "title": "Inception",
    "genres": ["Sci-Fi", "Thriller"]
  }'
```

**Adicionar uma Avaliação:**

```bash
curl -X POST http://localhost:8000/ratings \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1001,
    "movie_id": 1001,
    "rating": 4.5
  }'
```

**Obter Recomendações:**

```bash
curl -X POST http://localhost:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1001,
    "n_recommendations": 5
  }'
```

**Obter Métricas de Avaliação:**

```bash
curl http://localhost:8000/evaluation/metrics
```

## Modelos de Recomendação

### Filtragem Colaborativa

A filtragem colaborativa funciona identificando usuários com preferências similares e recomendando itens que usuários similares gostaram. O sistema utiliza Decomposição em Valores Singulares (SVD) para reduzir a dimensionalidade da matriz usuário-filme, capturando padrões latentes nos dados.

**Vantagens:** Funciona bem com dados históricos ricos e pode descobrir preferências não óbvias. **Limitações:** Sofre com o problema de "cold start" para novos usuários ou itens, e pode ser computacionalmente intensiva com grandes volumes de dados.

### Filtragem Baseada em Conteúdo

A filtragem baseada em conteúdo recomenda itens similares aos que o usuário já gostou, analisando características dos itens (como gêneros de filmes). O sistema calcula a similaridade entre filmes usando a distância do cosseno entre seus vetores de características.

**Vantagens:** Funciona bem para novos usuários e não sofre com cold start. Oferece recomendações explicáveis baseadas em características. **Limitações:** Pode ser limitada pela qualidade das características disponíveis e tende a recomendar itens similares.

### Modelo Híbrido

O modelo híbrido combina filtragem colaborativa (peso 60%) e filtragem baseada em conteúdo (peso 40%), aproveitando os benefícios de ambas as abordagens. O sistema obtém recomendações de ambos os modelos e as combina com base nos pesos configurados.

**Vantagens:** Oferece melhor cobertura de casos de uso, reduz problemas de cold start e fornece recomendações mais robustas. **Configuração:** Os pesos podem ser ajustados no código para otimizar o desempenho conforme necessário.

## Métricas de Avaliação

O sistema implementa as seguintes métricas para avaliar a qualidade das recomendações:

**Precision@K:** Proporção de itens recomendados que são relevantes. Calcula-se como: `Precision@K = (itens relevantes em top-K) / K`. Valores mais altos indicam que as recomendações são geralmente corretas.

**Recall@K:** Proporção de itens relevantes que foram recomendados. Calcula-se como: `Recall@K = (itens relevantes em top-K) / (total de itens relevantes)`. Valores mais altos indicam que o sistema encontra a maioria dos itens relevantes.

**F-Measure:** Média harmônica entre Precision e Recall. Oferece um equilíbrio entre as duas métricas e é útil quando ambas são importantes.

**Mean Average Precision (MAP):** Média de Average Precision calculada para múltiplos usuários. Oferece uma visão geral da qualidade das recomendações em todo o sistema.

**Cobertura:** Proporção de itens únicos recomendados em relação ao catálogo total. Valores mais altos indicam que o sistema recomenda uma variedade maior de itens.

**Diversidade:** Medida de dissimilaridade entre itens recomendados. Valores mais altos indicam que o sistema recomenda itens diversos.

## Dados Utilizados

O sistema utiliza o dataset MovieLens 100K, que contém 100.000 avaliações de 943 usuários sobre 1.682 filmes. O dataset é baixado automaticamente na primeira execução.

**Estrutura dos Dados:** O dataset inclui informações de usuários (idade, gênero, ocupação), filmes (título, data de lançamento, gêneros) e avaliações (usuário, filme, rating de 1-5, timestamp).

**Processamento:** Os dados são carregados em memória e processados em uma matriz usuário-filme, onde cada célula contém a avaliação do usuário para o filme (ou NaN se não avaliado).

## Testes

Execute os testes unitários com:

```bash
pytest tests/ -v
```

Os testes cobrem:

- Inicialização dos modelos
- Treinamento dos modelos
- Geração de recomendações
- Cálculo de métricas de avaliação
- Salvamento e carregamento de modelos

## Decisões de Design

**Armazenamento em Memória:** Na versão atual, os dados são armazenados em memória para simplificar a demonstração. Em produção, seria recomendável usar um banco de dados como MySQL ou PostgreSQL para persistência de dados.

**Modelo Híbrido com Pesos:** O modelo híbrido utiliza pesos configuráveis (60% colaborativo, 40% conteúdo) para combinar as recomendações. Esses pesos podem ser ajustados conforme necessário para otimizar o desempenho.

**SVD para Filtragem Colaborativa:** Utilizamos Truncated SVD com 50 fatores latentes para reduzir a dimensionalidade da matriz usuário-filme, balanceando precisão e eficiência computacional.

**Similaridade do Cosseno:** Utilizamos similaridade do cosseno para calcular similaridade entre usuários e filmes, uma métrica padrão em sistemas de recomendação.

## Próximos Passos e Melhorias

Possíveis extensões do sistema incluem:

- **Integração com Banco de Dados:** Migrar do armazenamento em memória para um banco de dados relacional para melhor persistência.
- **Autenticação e Autorização:** Implementar autenticação de usuários e controle de acesso.
- **Cache e Otimização:** Adicionar cache para recomendações frequentes e otimizar a performance.
- **Feedback em Tempo Real:** Implementar atualização contínua do modelo com feedback dos usuários.
- **Análise de Sentimento:** Integrar análise de sentimento de reviews para melhorar as recomendações.
- **Testes A/B:** Implementar framework para testes A/B de diferentes estratégias de recomendação.
- **Monitoramento:** Adicionar logging e monitoramento para rastrear performance em produção.

## Troubleshooting

**Erro ao baixar dataset:** Se o download do MovieLens falhar, o sistema criará dados sintéticos de demonstração automaticamente.

**Porta 8000 já em uso:** Se a porta 8000 estiver ocupada, você pode especificar uma porta diferente:

```bash
python app.py --port 8001
```

**Ou com Docker:**

```bash
docker-compose down  # Parar containers anteriores
docker-compose up
```

**Modelo não carregado:** Certifique-se de executar `python train_model.py` antes de iniciar a API, ou deixe a API treinar automaticamente na inicialização.

## Contribuindo

Para contribuir com melhorias:

1. Faça um fork do repositório
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## Licença

Este projeto está disponível sob a licença MIT. Veja o arquivo LICENSE para mais detalhes.

## Referências

- **FastAPI Documentation:** https://fastapi.tiangolo.com/
- **Scikit-learn:** https://scikit-learn.org/
- **MovieLens Dataset:** https://grouplens.org/datasets/movielens/
- **Docker Documentation:** https://docs.docker.com/
- **Recommendation Systems:** https://en.wikipedia.org/wiki/Recommender_system

## Contato

Para dúvidas ou sugestões sobre o projeto, entre em contato através do repositório.

---

**Desenvolvido por:** Manus AI  
**Data:** Novembro 2025  
**Versão:** 1.0.0
