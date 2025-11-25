#!/usr/bin/env python3
"""
Script para treinar o modelo de recomendação.
Pode ser executado independentemente ou como parte da inicialização da API.
"""

import os
import sys
from recommendation_system import (
    DataLoader,
    HybridModel,
    RecommendationEvaluator,
    ClusteringEvaluator
)
import numpy as np


def main():
    """Função principal de treinamento."""
    print("=" * 60)
    print("SISTEMA DE RECOMENDAÇÃO - TREINAMENTO DO MODELO")
    print("=" * 60)
    
    # Criar diretórios necessários
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # Carregar dados
    print("\n1. Carregando dados...")
    data_loader = DataLoader(data_dir="data")
    movies_df, ratings_df, users_df = data_loader.load_data()
    
    # Exibir estatísticas
    print("\n2. Estatísticas dos dados:")
    stats = data_loader.get_statistics()
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.4f}")
        else:
            print(f"   {key}: {value}")
    
    # Preparar dados
    print("\n3. Preparando dados...")
    user_movie_matrix = data_loader.get_user_movie_matrix()
    movie_features = data_loader.get_movie_features()
    print(f"   Matriz usuário-filme: {user_movie_matrix.shape}")
    print(f"   Features de filme: {movie_features.shape}")
    
    # Treinar modelo
    print("\n4. Treinando modelo híbrido...")
    model = HybridModel(cf_weight=0.6, cb_weight=0.4)
    model.fit(user_movie_matrix, movie_features)
    
    # Salvar modelo
    print("\n5. Salvando modelo...")
    model.save("models/hybrid_model.pkl")
    
    # Avaliar modelo
    print("\n6. Avaliando modelo...")
    evaluator = RecommendationEvaluator()
    metrics = evaluator.evaluate_model(model, user_movie_matrix, test_ratio=0.2, k=5)
    evaluator.print_metrics()
    
    # Testar recomendações
    print("\n7. Testando recomendações...")
    test_user_id = 1
    recommendations = model.get_recommendations(test_user_id, n_recommendations=5)
    print(f"   Recomendações para usuário {test_user_id}:")
    for i, movie_id in enumerate(recommendations, 1):
        movie_title = movies_df[movies_df['movie_id'] == movie_id]['title'].values
        if len(movie_title) > 0:
            print(f"     {i}. Filme {movie_id}: {movie_title[0]}")
        else:
            print(f"     {i}. Filme {movie_id}")
    
    # Clustering evaluation (opcional)
    print("\n8. Avaliando clustering de usuários...")
    clustering_evaluator = ClusteringEvaluator()
    
    # Usar matriz de usuários do modelo CF
    user_vectors = model.cf_model.user_matrix
    clustering_metrics = clustering_evaluator.evaluate_clustering(
        user_vectors,
        n_clusters_range=(2, 5)
    )
    clustering_evaluator.print_metrics()
    
    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print("\nPróximos passos:")
    print("1. Executar a API: python app.py")
    print("2. Ou usar Docker: docker-compose up")
    print("3. Acessar documentação: http://localhost:8000/docs")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nErro durante o treinamento: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
