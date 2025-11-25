"""
Módulo para avaliação de modelos de recomendação.
Implementa métricas como Precision, Recall, F-Measure e Silhouette.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score
from typing import List, Dict, Tuple
from sklearn.cluster import KMeans


class RecommendationEvaluator:
    """
    Avaliador de modelos de recomendação.
    Calcula métricas de qualidade das recomendações.
    """
    
    def __init__(self):
        """Inicializa o avaliador."""
        self.metrics = {}
    
    def precision_at_k(self, recommendations: List[int], relevant_items: List[int], k: int = 5) -> float:
        """
        Calcula Precision@K.
        Proporção de itens recomendados que são relevantes.
        
        Args:
            recommendations: Lista de itens recomendados
            relevant_items: Lista de itens relevantes (que o usuário gostou)
            k: Número de recomendações a considerar
            
        Returns:
            Precision@K (0-1)
        """
        if k == 0:
            return 0.0
        
        recommendations_k = recommendations[:k]
        relevant_count = len(set(recommendations_k) & set(relevant_items))
        
        return relevant_count / k if k > 0 else 0.0
    
    def recall_at_k(self, recommendations: List[int], relevant_items: List[int], k: int = 5) -> float:
        """
        Calcula Recall@K.
        Proporção de itens relevantes que foram recomendados.
        
        Args:
            recommendations: Lista de itens recomendados
            relevant_items: Lista de itens relevantes
            k: Número de recomendações a considerar
            
        Returns:
            Recall@K (0-1)
        """
        if len(relevant_items) == 0:
            return 0.0
        
        recommendations_k = recommendations[:k]
        relevant_count = len(set(recommendations_k) & set(relevant_items))
        
        return relevant_count / len(relevant_items)
    
    def f_measure(self, precision: float, recall: float, beta: float = 1.0) -> float:
        """
        Calcula F-Measure (média harmônica de Precision e Recall).
        
        Args:
            precision: Precision do modelo
            recall: Recall do modelo
            beta: Peso relativo (1.0 = peso igual)
            
        Returns:
            F-Measure (0-1)
        """
        if precision + recall == 0:
            return 0.0
        
        return (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)
    
    def mean_average_precision(self, recommendations_list: List[List[int]], 
                              relevant_items_list: List[List[int]], k: int = 5) -> float:
        """
        Calcula Mean Average Precision (MAP).
        Média de AP para múltiplos usuários.
        
        Args:
            recommendations_list: Lista de recomendações para cada usuário
            relevant_items_list: Lista de itens relevantes para cada usuário
            k: Número de recomendações a considerar
            
        Returns:
            MAP (0-1)
        """
        aps = []
        
        for recommendations, relevant_items in zip(recommendations_list, relevant_items_list):
            ap = 0.0
            hits = 0
            
            for i, item in enumerate(recommendations[:k]):
                if item in relevant_items:
                    hits += 1
                    ap += hits / (i + 1)
            
            if len(relevant_items) > 0:
                ap /= min(len(relevant_items), k)
            
            aps.append(ap)
        
        return np.mean(aps) if aps else 0.0
    
    def coverage(self, recommendations_list: List[List[int]], total_items: int) -> float:
        """
        Calcula cobertura de catálogo.
        Proporção de itens únicos recomendados em relação ao total.
        
        Args:
            recommendations_list: Lista de recomendações para cada usuário
            total_items: Número total de itens no catálogo
            
        Returns:
            Cobertura (0-1)
        """
        unique_items = set()
        for recommendations in recommendations_list:
            unique_items.update(recommendations)
        
        return len(unique_items) / total_items if total_items > 0 else 0.0
    
    def diversity(self, recommendations_list: List[List[int]], 
                 similarity_matrix: np.ndarray) -> float:
        """
        Calcula diversidade média das recomendações.
        Baseado na dissimilaridade entre itens recomendados.
        
        Args:
            recommendations_list: Lista de recomendações para cada usuário
            similarity_matrix: Matriz de similaridade entre itens
            
        Returns:
            Diversidade (0-1, onde 1 é máxima diversidade)
        """
        diversities = []
        
        for recommendations in recommendations_list:
            if len(recommendations) <= 1:
                diversities.append(1.0)
                continue
            
            total_dissimilarity = 0
            count = 0
            
            for i in range(len(recommendations)):
                for j in range(i + 1, len(recommendations)):
                    item_i = recommendations[i]
                    item_j = recommendations[j]
                    
                    if item_i < len(similarity_matrix) and item_j < len(similarity_matrix):
                        similarity = similarity_matrix[item_i][item_j]
                        dissimilarity = 1 - similarity
                        total_dissimilarity += dissimilarity
                        count += 1
            
            if count > 0:
                diversities.append(total_dissimilarity / count)
            else:
                diversities.append(0.0)
        
        return np.mean(diversities) if diversities else 0.0
    
    def evaluate_model(self, model, user_movie_matrix: pd.DataFrame, 
                      test_ratio: float = 0.2, k: int = 5) -> Dict:
        """
        Avalia um modelo de recomendação completo.
        
        Args:
            model: Modelo de recomendação treinado
            user_movie_matrix: Matriz usuário-filme com avaliações
            test_ratio: Proporção de dados para teste
            k: Número de recomendações a considerar
            
        Returns:
            Dicionário com métricas de avaliação
        """
        # Dividir dados em treino e teste
        test_size = int(len(user_movie_matrix) * test_ratio)
        test_users = user_movie_matrix.index[:test_size]
        
        precisions = []
        recalls = []
        f_measures = []
        
        for user_id in test_users:
            # Obter filmes que o usuário avaliou (ratings >= 4 são considerados relevantes)
            user_ratings = user_movie_matrix.loc[user_id]
            relevant_items = user_ratings[user_ratings >= 4].index.tolist()
            
            if len(relevant_items) == 0:
                continue
            
            # Obter recomendações
            recommendations = model.get_recommendations(user_id, n_recommendations=k)
            
            # Calcular métricas
            precision = self.precision_at_k(recommendations, relevant_items, k)
            recall = self.recall_at_k(recommendations, relevant_items, k)
            f_measure = self.f_measure(precision, recall)
            
            precisions.append(precision)
            recalls.append(recall)
            f_measures.append(f_measure)
        
        results = {
            'precision_at_k': np.mean(precisions) if precisions else 0.0,
            'recall_at_k': np.mean(recalls) if recalls else 0.0,
            'f_measure': np.mean(f_measures) if f_measures else 0.0,
            'num_test_users': len(test_users),
            'num_evaluated_users': len(precisions)
        }
        
        self.metrics = results
        return results
    
    def print_metrics(self) -> None:
        """Imprime as métricas calculadas."""
        print("\n=== Métricas de Avaliação ===")
        for metric, value in self.metrics.items():
            if isinstance(value, float):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")


class ClusteringEvaluator:
    """
    Avaliador para clustering de usuários/filmes.
    Implementa métricas de coesão e separação.
    """
    
    def __init__(self):
        """Inicializa o avaliador."""
        self.metrics = {}
    
    def silhouette_coefficient(self, X: np.ndarray, labels: np.ndarray) -> float:
        """
        Calcula o coeficiente Silhueta.
        Mede o quão bem definidos são os clusters (entre -1 e 1).
        
        Args:
            X: Dados (matriz de features)
            labels: Labels de cluster para cada amostra
            
        Returns:
            Coeficiente Silhueta (-1 a 1)
        """
        return silhouette_score(X, labels)
    
    def davies_bouldin_index(self, X: np.ndarray, labels: np.ndarray) -> float:
        """
        Calcula o índice Davies-Bouldin.
        Quanto menor, melhor (clusters bem separados).
        
        Args:
            X: Dados (matriz de features)
            labels: Labels de cluster para cada amostra
            
        Returns:
            Índice Davies-Bouldin (0+)
        """
        return davies_bouldin_score(X, labels)
    
    def within_cluster_sum_of_squares(self, X: np.ndarray, labels: np.ndarray) -> float:
        """
        Calcula a soma dos quadrados intra-cluster (WCSS).
        Mede a coesão dos clusters.
        
        Args:
            X: Dados (matriz de features)
            labels: Labels de cluster para cada amostra
            
        Returns:
            WCSS
        """
        wcss = 0
        for cluster_id in np.unique(labels):
            cluster_points = X[labels == cluster_id]
            centroid = cluster_points.mean(axis=0)
            wcss += np.sum((cluster_points - centroid) ** 2)
        
        return wcss
    
    def evaluate_clustering(self, X: np.ndarray, n_clusters_range: Tuple[int, int] = (2, 10)) -> Dict:
        """
        Avalia clustering com diferentes números de clusters.
        
        Args:
            X: Dados (matriz de features)
            n_clusters_range: Intervalo de números de clusters a testar
            
        Returns:
            Dicionário com métricas para cada número de clusters
        """
        results = {}
        
        for n_clusters in range(n_clusters_range[0], n_clusters_range[1] + 1):
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            
            silhouette = self.silhouette_coefficient(X, labels)
            davies_bouldin = self.davies_bouldin_index(X, labels)
            wcss = self.within_cluster_sum_of_squares(X, labels)
            
            results[n_clusters] = {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'wcss': wcss
            }
        
        self.metrics = results
        return results
    
    def print_metrics(self) -> None:
        """Imprime as métricas de clustering."""
        print("\n=== Métricas de Clustering ===")
        for n_clusters, metrics in self.metrics.items():
            print(f"\nClusters: {n_clusters}")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
