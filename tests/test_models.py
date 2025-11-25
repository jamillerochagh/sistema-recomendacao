"""
Testes unitários para modelos de recomendação.
"""

import pytest
import numpy as np
import pandas as pd
from recommendation_system import (
    CollaborativeFilteringModel,
    ContentBasedModel,
    HybridModel,
    RecommendationEvaluator
)


@pytest.fixture
def sample_data():
    """Cria dados de exemplo para testes."""
    # Criar matriz usuário-filme
    user_movie_matrix = pd.DataFrame(
        np.random.randint(1, 6, size=(10, 20)),
        index=range(1, 11),
        columns=range(1, 21)
    )
    
    # Adicionar alguns NaN para simular dados esparsos
    for _ in range(50):
        i, j = np.random.randint(0, 10), np.random.randint(0, 20)
        user_movie_matrix.iloc[i, j] = np.nan
    
    # Criar features de filme (gêneros)
    movie_features = pd.DataFrame(
        np.random.randint(0, 2, size=(20, 5)),
        index=range(1, 21),
        columns=['action', 'comedy', 'drama', 'horror', 'romance']
    )
    
    return user_movie_matrix, movie_features


class TestCollaborativeFilteringModel:
    """Testes para modelo de filtragem colaborativa."""
    
    def test_model_initialization(self):
        """Testa inicialização do modelo."""
        model = CollaborativeFilteringModel(n_factors=10)
        assert model.n_factors == 10
        assert model.user_matrix is None
        assert model.movie_matrix is None
    
    def test_model_fit(self, sample_data):
        """Testa treinamento do modelo."""
        user_movie_matrix, _ = sample_data
        model = CollaborativeFilteringModel(n_factors=5)
        
        model.fit(user_movie_matrix)
        
        assert model.user_matrix is not None
        assert model.movie_matrix is not None
        assert model.user_matrix.shape[0] == len(user_movie_matrix)
        assert model.movie_matrix.shape[0] == len(user_movie_matrix.columns)
    
    def test_get_recommendations(self, sample_data):
        """Testa obtenção de recomendações."""
        user_movie_matrix, _ = sample_data
        model = CollaborativeFilteringModel(n_factors=5)
        model.fit(user_movie_matrix)
        
        recommendations = model.get_recommendations(user_id=1, n_recommendations=5)
        
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 5
        assert all(isinstance(r, (int, np.integer)) for r in recommendations)
    
    def test_get_recommendations_new_user(self, sample_data):
        """Testa recomendações para novo usuário."""
        user_movie_matrix, _ = sample_data
        model = CollaborativeFilteringModel(n_factors=5)
        model.fit(user_movie_matrix)
        
        # Usuário que não existe
        recommendations = model.get_recommendations(user_id=999, n_recommendations=5)
        
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0


class TestContentBasedModel:
    """Testes para modelo de filtragem baseada em conteúdo."""
    
    def test_model_initialization(self):
        """Testa inicialização do modelo."""
        model = ContentBasedModel()
        assert model.movie_features is None
        assert model.movie_similarity_matrix is None
    
    def test_model_fit(self, sample_data):
        """Testa treinamento do modelo."""
        user_movie_matrix, movie_features = sample_data
        model = ContentBasedModel()
        
        model.fit(movie_features, user_movie_matrix)
        
        assert model.movie_features is not None
        assert model.movie_similarity_matrix is not None
        assert model.movie_similarity_matrix.shape == (len(movie_features), len(movie_features))
    
    def test_get_recommendations(self, sample_data):
        """Testa obtenção de recomendações."""
        user_movie_matrix, movie_features = sample_data
        model = ContentBasedModel()
        model.fit(movie_features, user_movie_matrix)
        
        recommendations = model.get_recommendations(user_id=1, n_recommendations=5)
        
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 5
        assert all(isinstance(r, (int, np.integer)) for r in recommendations)


class TestHybridModel:
    """Testes para modelo híbrido."""
    
    def test_model_initialization(self):
        """Testa inicialização do modelo."""
        model = HybridModel(cf_weight=0.6, cb_weight=0.4)
        assert model.cf_weight > 0
        assert model.cb_weight > 0
        assert abs((model.cf_weight + model.cb_weight) - 1.0) < 0.01
    
    def test_model_fit(self, sample_data):
        """Testa treinamento do modelo."""
        user_movie_matrix, movie_features = sample_data
        model = HybridModel()
        
        model.fit(user_movie_matrix, movie_features)
        
        assert model.cf_model.user_matrix is not None
        assert model.cb_model.movie_similarity_matrix is not None
    
    def test_get_recommendations(self, sample_data):
        """Testa obtenção de recomendações."""
        user_movie_matrix, movie_features = sample_data
        model = HybridModel()
        model.fit(user_movie_matrix, movie_features)
        
        recommendations = model.get_recommendations(user_id=1, n_recommendations=5)
        
        assert isinstance(recommendations, list)
        assert len(recommendations) <= 5
        assert all(isinstance(r, (int, np.integer)) for r in recommendations)
    
    def test_model_save_load(self, sample_data, tmp_path):
        """Testa salvamento e carregamento do modelo."""
        user_movie_matrix, movie_features = sample_data
        model = HybridModel()
        model.fit(user_movie_matrix, movie_features)
        
        # Salvar
        model_path = tmp_path / "test_model.pkl"
        model.save(str(model_path))
        
        assert model_path.exists()
        
        # Carregar
        loaded_model = HybridModel.load(str(model_path))
        
        # Verificar que o modelo carregado funciona
        recommendations = loaded_model.get_recommendations(user_id=1, n_recommendations=5)
        assert isinstance(recommendations, list)


class TestRecommendationEvaluator:
    """Testes para avaliador de recomendações."""
    
    def test_precision_at_k(self):
        """Testa cálculo de Precision@K."""
        evaluator = RecommendationEvaluator()
        
        recommendations = [1, 2, 3, 4, 5]
        relevant_items = [1, 3, 5, 7]
        
        precision = evaluator.precision_at_k(recommendations, relevant_items, k=5)
        
        # 3 itens relevantes em 5 recomendações = 0.6
        assert abs(precision - 0.6) < 0.01
    
    def test_recall_at_k(self):
        """Testa cálculo de Recall@K."""
        evaluator = RecommendationEvaluator()
        
        recommendations = [1, 2, 3, 4, 5]
        relevant_items = [1, 3, 5, 7]
        
        recall = evaluator.recall_at_k(recommendations, relevant_items, k=5)
        
        # 3 itens relevantes em 4 relevantes = 0.75
        assert abs(recall - 0.75) < 0.01
    
    def test_f_measure(self):
        """Testa cálculo de F-Measure."""
        evaluator = RecommendationEvaluator()
        
        precision = 0.8
        recall = 0.6
        
        f_measure = evaluator.f_measure(precision, recall)
        
        # F1 = 2 * (0.8 * 0.6) / (0.8 + 0.6) = 0.685...
        expected = 2 * (precision * recall) / (precision + recall)
        assert abs(f_measure - expected) < 0.01
    
    def test_coverage(self):
        """Testa cálculo de cobertura."""
        evaluator = RecommendationEvaluator()
        
        recommendations_list = [
            [1, 2, 3],
            [2, 3, 4],
            [4, 5, 6]
        ]
        total_items = 10
        
        coverage = evaluator.coverage(recommendations_list, total_items)
        
        # 6 itens únicos em 10 = 0.6
        assert abs(coverage - 0.6) < 0.01
    
    def test_mean_average_precision(self):
        """Testa cálculo de Mean Average Precision."""
        evaluator = RecommendationEvaluator()
        
        recommendations_list = [
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 6]
        ]
        relevant_items_list = [
            [1, 3, 5],
            [2, 4, 6]
        ]
        
        map_score = evaluator.mean_average_precision(recommendations_list, relevant_items_list, k=5)
        
        assert 0 <= map_score <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
