"""
API FastAPI para Sistema de Recomendação.
Fornece endpoints para gerenciar usuários, filmes e obter recomendações.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
import os
import json
from datetime import datetime
import asyncio

from recommendation_system import (
    DataLoader, HybridModel, RecommendationEvaluator, ClusteringEvaluator
)

# ============= Modelos Pydantic =============

class UserCreate(BaseModel):
    """Modelo para criar um novo usuário."""
    user_id: int
    name: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None


class MovieCreate(BaseModel):
    """Modelo para criar um novo filme."""
    movie_id: int
    title: str
    genres: Optional[List[str]] = None


class RatingCreate(BaseModel):
    """Modelo para criar uma avaliação."""
    user_id: int
    movie_id: int
    rating: float  # 1-5


class RecommendationRequest(BaseModel):
    """Modelo para requisitar recomendações."""
    user_id: int
    n_recommendations: int = 5


class RecommendationResponse(BaseModel):
    """Modelo para resposta de recomendações."""
    user_id: int
    recommendations: List[int]
    movie_titles: List[str]
    timestamp: str


class ModelStats(BaseModel):
    """Modelo para estatísticas do modelo."""
    num_users: int
    num_movies: int
    num_ratings: int
    avg_rating: float
    sparsity: float
    model_trained: bool


# ============= Inicialização da Aplicação =============

app = FastAPI(
    title="Sistema de Recomendação",
    description="API para sistema de recomendação de filmes usando Machine Learning",
    version="1.0.0"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============= Variáveis Globais =============

# Armazenamento em memória (em produção, usar banco de dados)
users_db: Dict[int, Dict] = {}
movies_db: Dict[int, Dict] = {}
ratings_db: List[Dict] = []

# Componentes do sistema
data_loader: Optional[DataLoader] = None
model: Optional[HybridModel] = None
evaluator: Optional[RecommendationEvaluator] = None
clustering_evaluator: Optional[ClusteringEvaluator] = None

# Estado do modelo
model_trained = False
model_path = "models/hybrid_model.pkl"


# ============= Inicialização =============

@app.on_event("startup")
async def startup_event():
    """Inicializa o sistema na inicialização da aplicação."""
    global data_loader, model, evaluator, clustering_evaluator, model_trained
    
    print("Iniciando Sistema de Recomendação...")
    
    # Inicializar componentes
    data_loader = DataLoader(data_dir="data")
    evaluator = RecommendationEvaluator()
    clustering_evaluator = ClusteringEvaluator()
    
    # Carregar dados
    try:
        movies_df, ratings_df, users_df = data_loader.load_data()
        
        # Carregar dados em memória
        for _, row in users_df.iterrows():
            users_db[int(row['user_id'])] = {
                'user_id': int(row['user_id']),
                'age': int(row['age']) if pd.notna(row['age']) else None,
                'gender': str(row['gender']) if pd.notna(row['gender']) else None,
            }
        
        for _, row in movies_df.iterrows():
            movies_db[int(row['movie_id'])] = {
                'movie_id': int(row['movie_id']),
                'title': str(row['title']),
                'genres': []  # Será preenchido com gêneros
            }
        
        for _, row in ratings_df.iterrows():
            ratings_db.append({
                'user_id': int(row['user_id']),
                'movie_id': int(row['movie_id']),
                'rating': float(row['rating']),
                'timestamp': int(row['timestamp']) if 'timestamp' in row else 0
            })
        
        # Treinar modelo
        print("Treinando modelo de recomendação...")
        user_movie_matrix = data_loader.get_user_movie_matrix()
        movie_features = data_loader.get_movie_features()
        
        model = HybridModel(cf_weight=0.6, cb_weight=0.4)
        model.fit(user_movie_matrix, movie_features)
        
        # Salvar modelo
        os.makedirs("models", exist_ok=True)
        model.save(model_path)
        
        model_trained = True
        print("Sistema de Recomendação iniciado com sucesso!")
        
    except Exception as e:
        print(f"Erro ao inicializar sistema: {e}")
        print("Sistema iniciado em modo degradado")


# ============= Endpoints de Saúde =============

@app.get("/health", tags=["Health"])
async def health_check():
    """Verifica a saúde da aplicação."""
    return {
        "status": "healthy",
        "model_trained": model_trained,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/stats", response_model=ModelStats, tags=["Stats"])
async def get_stats():
    """Retorna estatísticas do modelo."""
    if data_loader is None:
        raise HTTPException(status_code=503, detail="Sistema não inicializado")
    
    stats = data_loader.get_statistics()
    return ModelStats(
        num_users=stats['num_users'],
        num_movies=stats['num_movies'],
        num_ratings=stats['num_ratings'],
        avg_rating=stats['avg_rating'],
        sparsity=stats['sparsity'],
        model_trained=model_trained
    )


# ============= Endpoints de Usuários =============

@app.post("/users", tags=["Users"])
async def create_user(user: UserCreate):
    """Cria um novo usuário."""
    if user.user_id in users_db:
        raise HTTPException(status_code=400, detail="Usuário já existe")
    
    users_db[user.user_id] = {
        'user_id': user.user_id,
        'name': user.name,
        'age': user.age,
        'gender': user.gender
    }
    
    return {
        "message": "Usuário criado com sucesso",
        "user": users_db[user.user_id]
    }


@app.get("/users/{user_id}", tags=["Users"])
async def get_user(user_id: int):
    """Obtém informações de um usuário."""
    if user_id not in users_db:
        raise HTTPException(status_code=404, detail="Usuário não encontrado")
    
    return users_db[user_id]


@app.get("/users", tags=["Users"])
async def list_users(skip: int = 0, limit: int = 10):
    """Lista usuários."""
    users_list = list(users_db.values())
    return {
        "total": len(users_list),
        "users": users_list[skip:skip + limit]
    }


# ============= Endpoints de Filmes =============

@app.post("/movies", tags=["Movies"])
async def create_movie(movie: MovieCreate):
    """Cria um novo filme."""
    if movie.movie_id in movies_db:
        raise HTTPException(status_code=400, detail="Filme já existe")
    
    movies_db[movie.movie_id] = {
        'movie_id': movie.movie_id,
        'title': movie.title,
        'genres': movie.genres or []
    }
    
    return {
        "message": "Filme criado com sucesso",
        "movie": movies_db[movie.movie_id]
    }


@app.get("/movies/{movie_id}", tags=["Movies"])
async def get_movie(movie_id: int):
    """Obtém informações de um filme."""
    if movie_id not in movies_db:
        raise HTTPException(status_code=404, detail="Filme não encontrado")
    
    return movies_db[movie_id]


@app.get("/movies", tags=["Movies"])
async def list_movies(skip: int = 0, limit: int = 10):
    """Lista filmes."""
    movies_list = list(movies_db.values())
    return {
        "total": len(movies_list),
        "movies": movies_list[skip:skip + limit]
    }


# ============= Endpoints de Avaliações =============

@app.post("/ratings", tags=["Ratings"])
async def create_rating(rating: RatingCreate):
    """Cria uma nova avaliação."""
    if rating.user_id not in users_db:
        raise HTTPException(status_code=404, detail="Usuário não encontrado")
    
    if rating.movie_id not in movies_db:
        raise HTTPException(status_code=404, detail="Filme não encontrado")
    
    if not (1 <= rating.rating <= 5):
        raise HTTPException(status_code=400, detail="Rating deve estar entre 1 e 5")
    
    # Verificar se já existe avaliação
    for r in ratings_db:
        if r['user_id'] == rating.user_id and r['movie_id'] == rating.movie_id:
            r['rating'] = rating.rating
            return {
                "message": "Avaliação atualizada com sucesso",
                "rating": r
            }
    
    # Criar nova avaliação
    new_rating = {
        'user_id': rating.user_id,
        'movie_id': rating.movie_id,
        'rating': rating.rating,
        'timestamp': int(datetime.now().timestamp())
    }
    ratings_db.append(new_rating)
    
    return {
        "message": "Avaliação criada com sucesso",
        "rating": new_rating
    }


@app.get("/ratings/user/{user_id}", tags=["Ratings"])
async def get_user_ratings(user_id: int):
    """Obtém todas as avaliações de um usuário."""
    if user_id not in users_db:
        raise HTTPException(status_code=404, detail="Usuário não encontrado")
    
    user_ratings = [r for r in ratings_db if r['user_id'] == user_id]
    return {
        "user_id": user_id,
        "total_ratings": len(user_ratings),
        "ratings": user_ratings
    }


# ============= Endpoints de Recomendações =============

@app.post("/recommendations", response_model=RecommendationResponse, tags=["Recommendations"])
async def get_recommendations(request: RecommendationRequest):
    """Obtém recomendações para um usuário."""
    if model is None or not model_trained:
        raise HTTPException(status_code=503, detail="Modelo não está treinado")
    
    if request.user_id not in users_db:
        raise HTTPException(status_code=404, detail="Usuário não encontrado")
    
    # Obter recomendações
    recommendations = model.get_recommendations(
        request.user_id,
        n_recommendations=request.n_recommendations
    )
    
    # Obter títulos dos filmes
    movie_titles = []
    for movie_id in recommendations:
        if movie_id in movies_db:
            movie_titles.append(movies_db[movie_id]['title'])
        else:
            movie_titles.append(f"Filme {movie_id}")
    
    return RecommendationResponse(
        user_id=request.user_id,
        recommendations=recommendations,
        movie_titles=movie_titles,
        timestamp=datetime.now().isoformat()
    )


# ============= Endpoints de Avaliação do Modelo =============

@app.get("/evaluation/metrics", tags=["Evaluation"])
async def get_evaluation_metrics():
    """Obtém métricas de avaliação do modelo."""
    if model is None or not model_trained:
        raise HTTPException(status_code=503, detail="Modelo não está treinado")
    
    if data_loader is None:
        raise HTTPException(status_code=503, detail="Data loader não inicializado")
    
    try:
        user_movie_matrix = data_loader.get_user_movie_matrix()
        metrics = evaluator.evaluate_model(model, user_movie_matrix, test_ratio=0.2, k=5)
        
        return {
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao calcular métricas: {str(e)}")


# ============= Documentação =============

@app.get("/", tags=["Root"])
async def root():
    """Endpoint raiz com informações da API."""
    return {
        "name": "Sistema de Recomendação",
        "version": "1.0.0",
        "description": "API para sistema de recomendação de filmes usando Machine Learning",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
        "stats": "/stats"
    }


# ============= Importações necessárias =============

import pandas as pd

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
