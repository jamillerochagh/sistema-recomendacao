"""
Módulo com modelos de recomendação.
Implementa filtragem colaborativa e baseada em conteúdo.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from typing import List, Dict, Tuple
import pickle
import os


class CollaborativeFilteringModel:
    """
    Modelo de filtragem colaborativa baseado em SVD.
    Reduz a dimensionalidade da matriz usuário-filme para encontrar padrões.
    """
    
    def __init__(self, n_factors: int = 50):
        """
        Inicializa o modelo.
        
        Args:
            n_factors: Número de fatores latentes para SVD
        """
        self.n_factors = n_factors
        self.user_matrix = None
        self.movie_matrix = None
        self.user_movie_matrix = None
        self.svd_model = None
        self.mean_rating = None
        
    def fit(self, user_movie_matrix: pd.DataFrame) -> None:
        """
        Treina o modelo de filtragem colaborativa.
        
        Args:
            user_movie_matrix: Matriz usuário-filme com avaliações
        """
        # Preencher valores faltantes com a média
        self.mean_rating = user_movie_matrix.fillna(0).mean().mean()
        matrix_filled = user_movie_matrix.fillna(self.mean_rating)
        
        # Aplicar SVD
        self.svd_model = TruncatedSVD(n_components=self.n_factors, random_state=42)
        self.user_matrix = self.svd_model.fit_transform(matrix_filled)
        
        # Reconstruir matriz de filmes
        self.movie_matrix = self.svd_model.components_.T
        
        self.user_movie_matrix = user_movie_matrix
        
        print(f"Modelo de filtragem colaborativa treinado com {self.n_factors} fatores")
        print(f"Variância explicada: {self.svd_model.explained_variance_ratio_.sum():.2%}")
    
    def get_recommendations(self, user_id: int, n_recommendations: int = 5, 
                           user_movie_matrix: pd.DataFrame = None) -> List[int]:
        """
        Obtém recomendações para um usuário.
        
        Args:
            user_id: ID do usuário
            n_recommendations: Número de recomendações
            user_movie_matrix: Matriz para verificar filmes já avaliados
            
        Returns:
            Lista de IDs de filmes recomendados
        """
        if self.user_matrix is None:
            raise ValueError("Modelo não foi treinado. Execute fit() primeiro.")
        
        # Verificar se o usuário existe
        if user_id not in self.user_movie_matrix.index:
            # Retornar filmes mais populares para novos usuários
            return self._get_popular_movies(n_recommendations)
        
        # Calcular similaridade entre o usuário e todos os filmes
        user_idx = list(self.user_movie_matrix.index).index(user_id)
        user_vector = self.user_matrix[user_idx]
        
        similarities = cosine_similarity([user_vector], self.movie_matrix)[0]
        
        # Obter filmes já avaliados pelo usuário
        user_ratings = self.user_movie_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings.notna()].index.tolist()
        
        # Ordenar filmes por similaridade, excluindo os já avaliados
        movie_ids = self.user_movie_matrix.columns.tolist()
        recommendations = []
        
        for idx in np.argsort(similarities)[::-1]:
            movie_id = movie_ids[idx]
            if movie_id not in rated_movies:
                recommendations.append(movie_id)
                if len(recommendations) >= n_recommendations:
                    break
        
        return recommendations
    
    def _get_popular_movies(self, n_recommendations: int) -> List[int]:
        """
        Retorna filmes mais populares (com mais avaliações).
        
        Args:
            n_recommendations: Número de recomendações
            
        Returns:
            Lista de IDs de filmes populares
        """
        movie_popularity = self.user_movie_matrix.count()
        return movie_popularity.nlargest(n_recommendations).index.tolist()


class ContentBasedModel:
    """
    Modelo de filtragem baseada em conteúdo.
    Usa características dos filmes (gêneros) para fazer recomendações.
    """
    
    def __init__(self):
        """Inicializa o modelo."""
        self.movie_features = None
        self.user_movie_matrix = None
        self.movie_similarity_matrix = None
        
    def fit(self, movie_features: pd.DataFrame, user_movie_matrix: pd.DataFrame) -> None:
        """
        Treina o modelo de filtragem baseada em conteúdo.
        
        Args:
            movie_features: DataFrame com features de gênero dos filmes
            user_movie_matrix: Matriz usuário-filme com avaliações
        """
        self.movie_features = movie_features
        self.user_movie_matrix = user_movie_matrix
        
        # Calcular matriz de similaridade entre filmes
        self.movie_similarity_matrix = cosine_similarity(movie_features)
        
        print(f"Modelo de filtragem baseada em conteúdo treinado")
        print(f"Filmes: {len(movie_features)}")
    
    def get_recommendations(self, user_id: int, n_recommendations: int = 5) -> List[int]:
        """
        Obtém recomendações para um usuário baseado em conteúdo.
        
        Args:
            user_id: ID do usuário
            n_recommendations: Número de recomendações
            
        Returns:
            Lista de IDs de filmes recomendados
        """
        if self.movie_similarity_matrix is None:
            raise ValueError("Modelo não foi treinado. Execute fit() primeiro.")
        
        # Verificar se o usuário existe
        if user_id not in self.user_movie_matrix.index:
            # Retornar filmes mais populares para novos usuários
            return self._get_popular_movies(n_recommendations)
        
        # Obter filmes avaliados pelo usuário
        user_ratings = self.user_movie_matrix.loc[user_id]
        rated_movies = user_ratings[user_ratings.notna()]
        
        if len(rated_movies) == 0:
            return self._get_popular_movies(n_recommendations)
        
        # Calcular score de recomendação para cada filme
        movie_scores = {}
        movie_ids = self.user_movie_matrix.columns.tolist()
        
        for movie_id in movie_ids:
            if movie_id in rated_movies.index:
                continue  # Pular filmes já avaliados
            
            movie_idx = list(self.movie_features.index).index(movie_id)
            
            # Calcular similaridade com filmes que o usuário gostou
            score = 0
            for rated_movie_id, rating in rated_movies.items():
                rated_movie_idx = list(self.movie_features.index).index(rated_movie_id)
                similarity = self.movie_similarity_matrix[movie_idx][rated_movie_idx]
                score += similarity * (rating / 5.0)  # Normalizar rating
            
            movie_scores[movie_id] = score
        
        # Ordenar e retornar top N
        recommendations = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)
        return [movie_id for movie_id, _ in recommendations[:n_recommendations]]
    
    def _get_popular_movies(self, n_recommendations: int) -> List[int]:
        """
        Retorna filmes mais populares.
        
        Args:
            n_recommendations: Número de recomendações
            
        Returns:
            Lista de IDs de filmes populares
        """
        movie_popularity = self.user_movie_matrix.count()
        return movie_popularity.nlargest(n_recommendations).index.tolist()


class HybridModel:
    """
    Modelo híbrido que combina filtragem colaborativa e baseada em conteúdo.
    """
    
    def __init__(self, cf_weight: float = 0.5, cb_weight: float = 0.5):
        """
        Inicializa o modelo híbrido.
        
        Args:
            cf_weight: Peso da filtragem colaborativa (0-1)
            cb_weight: Peso da filtragem baseada em conteúdo (0-1)
        """
        self.cf_model = CollaborativeFilteringModel()
        self.cb_model = ContentBasedModel()
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        
        # Normalizar pesos
        total_weight = cf_weight + cb_weight
        self.cf_weight /= total_weight
        self.cb_weight /= total_weight
    
    def fit(self, user_movie_matrix: pd.DataFrame, movie_features: pd.DataFrame) -> None:
        """
        Treina ambos os modelos.
        
        Args:
            user_movie_matrix: Matriz usuário-filme com avaliações
            movie_features: DataFrame com features de gênero dos filmes
        """
        self.cf_model.fit(user_movie_matrix)
        self.cb_model.fit(movie_features, user_movie_matrix)
        
        print(f"Modelo híbrido treinado")
        print(f"  Peso CF: {self.cf_weight:.1%}")
        print(f"  Peso CB: {self.cb_weight:.1%}")
    
    def get_recommendations(self, user_id: int, n_recommendations: int = 5) -> List[int]:
        """
        Obtém recomendações usando o modelo híbrido.
        
        Args:
            user_id: ID do usuário
            n_recommendations: Número de recomendações
            
        Returns:
            Lista de IDs de filmes recomendados
        """
        # Obter recomendações de ambos os modelos
        cf_recommendations = self.cf_model.get_recommendations(user_id, n_recommendations * 2)
        cb_recommendations = self.cb_model.get_recommendations(user_id, n_recommendations * 2)
        
        # Combinar recomendações com pesos
        recommendation_scores = {}
        
        for idx, movie_id in enumerate(cf_recommendations):
            score = (1 - idx / len(cf_recommendations)) * self.cf_weight
            recommendation_scores[movie_id] = recommendation_scores.get(movie_id, 0) + score
        
        for idx, movie_id in enumerate(cb_recommendations):
            score = (1 - idx / len(cb_recommendations)) * self.cb_weight
            recommendation_scores[movie_id] = recommendation_scores.get(movie_id, 0) + score
        
        # Ordenar e retornar top N
        recommendations = sorted(recommendation_scores.items(), key=lambda x: x[1], reverse=True)
        return [movie_id for movie_id, _ in recommendations[:n_recommendations]]
    
    def save(self, path: str) -> None:
        """
        Salva o modelo em arquivo.
        
        Args:
            path: Caminho do arquivo
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Modelo salvo em {path}")
    
    @staticmethod
    def load(path: str) -> 'HybridModel':
        """
        Carrega o modelo de arquivo.
        
        Args:
            path: Caminho do arquivo
            
        Returns:
            Modelo carregado
        """
        with open(path, 'rb') as f:
            model = pickle.load(f)
        print(f"Modelo carregado de {path}")
        return model
