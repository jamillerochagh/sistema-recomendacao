"""
Módulo para carregamento e processamento de dados de recomendação.
Utiliza o dataset MovieLens 100K para demonstração.
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import urllib.request
import zipfile


class DataLoader:
    """Carrega e processa dados de filmes e avaliações."""
    
    def __init__(self, data_dir: str = "data"):
        """
        Inicializa o carregador de dados.
        
        Args:
            data_dir: Diretório para armazenar dados
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.movies_df = None
        self.ratings_df = None
        self.users_df = None
        
    def download_movielens_data(self) -> None:
        """
        Baixa o dataset MovieLens 100K se não existir localmente.
        """
        data_path = os.path.join(self.data_dir, "ml-100k")
        
        if os.path.exists(data_path):
            print(f"Dataset já existe em {data_path}")
            return
            
        print("Baixando MovieLens 100K dataset...")
        url = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
        zip_path = os.path.join(self.data_dir, "ml-100k.zip")
        
        try:
            urllib.request.urlretrieve(url, zip_path)
            print(f"Dataset baixado em {zip_path}")
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.data_dir)
            
            # Renomear pasta extraída
            extracted_path = os.path.join(self.data_dir, "ml-100k")
            if not os.path.exists(extracted_path):
                import shutil
                for item in os.listdir(self.data_dir):
                    if item.startswith("ml-") and os.path.isdir(os.path.join(self.data_dir, item)):
                        shutil.move(os.path.join(self.data_dir, item), extracted_path)
                        break
            
            os.remove(zip_path)
            print("Dataset extraído com sucesso")
        except Exception as e:
            print(f"Erro ao baixar dataset: {e}")
            print("Usando dataset sintético de demonstração")
            self._create_synthetic_data()
    
    def _create_synthetic_data(self) -> None:
        """
        Cria dados sintéticos para demonstração quando o download falha.
        """
        data_path = os.path.join(self.data_dir, "ml-100k")
        os.makedirs(data_path, exist_ok=True)
        
        # Criar dados sintéticos de filmes
        movies_data = {
            'movie_id': range(1, 51),
            'title': [f'Movie {i}' for i in range(1, 51)],
            'release_date': ['01-Jan-1995'] * 50,
            'genres': ['Action|Adventure'] * 50
        }
        movies_df = pd.DataFrame(movies_data)
        movies_df.to_csv(os.path.join(data_path, 'u.item'), sep='|', index=False, header=False)
        
        # Criar dados sintéticos de avaliações
        np.random.seed(42)
        ratings_data = {
            'user_id': np.repeat(range(1, 101), 10),
            'movie_id': np.tile(range(1, 51), 20)[:1000],
            'rating': np.random.randint(1, 6, 1000),
            'timestamp': [0] * 1000
        }
        ratings_df = pd.DataFrame(ratings_data)
        ratings_df.to_csv(os.path.join(data_path, 'u.data'), sep='\t', index=False, header=False)
        
        print("Dados sintéticos criados para demonstração")
    
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Carrega os dados de filmes e avaliações.
        
        Returns:
            Tupla contendo (movies_df, ratings_df, users_df)
        """
        data_path = os.path.join(self.data_dir, "ml-100k")
        
        if not os.path.exists(data_path):
            self.download_movielens_data()
        
        # Carregar dados de filmes
        movies_path = os.path.join(data_path, "u.item")
        self.movies_df = pd.read_csv(
            movies_path,
            sep='|',
            encoding='latin-1',
            header=None,
            names=['movie_id', 'title', 'release_date', 'video_release_date', 
                   'imdb_url', 'unknown', 'action', 'adventure', 'animation',
                   'childrens', 'comedy', 'crime', 'documentary', 'drama',
                   'fantasy', 'film_noir', 'horror', 'musical', 'mystery',
                   'romance', 'sci_fi', 'thriller', 'war', 'western']
        )
        
        # Carregar dados de avaliações
        ratings_path = os.path.join(data_path, "u.data")
        self.ratings_df = pd.read_csv(
            ratings_path,
            sep='\t',
            header=None,
            names=['user_id', 'movie_id', 'rating', 'timestamp']
        )
        
        # Carregar dados de usuários
        users_path = os.path.join(data_path, "u.user")
        if os.path.exists(users_path):
            self.users_df = pd.read_csv(
                users_path,
                sep='|',
                header=None,
                names=['user_id', 'age', 'gender', 'occupation', 'zip_code']
            )
        else:
            # Criar dados de usuários sintéticos
            self.users_df = pd.DataFrame({
                'user_id': self.ratings_df['user_id'].unique(),
                'age': np.random.randint(18, 80, len(self.ratings_df['user_id'].unique())),
                'gender': np.random.choice(['M', 'F'], len(self.ratings_df['user_id'].unique())),
                'occupation': 'other',
                'zip_code': '00000'
            })
        
        print(f"Dados carregados com sucesso!")
        print(f"  - Filmes: {len(self.movies_df)}")
        print(f"  - Avaliações: {len(self.ratings_df)}")
        print(f"  - Usuários: {len(self.users_df)}")
        
        return self.movies_df, self.ratings_df, self.users_df
    
    def get_user_movie_matrix(self) -> pd.DataFrame:
        """
        Cria uma matriz usuário-filme com as avaliações.
        
        Returns:
            DataFrame com usuários como linhas e filmes como colunas
        """
        if self.ratings_df is None:
            self.load_data()
        
        return self.ratings_df.pivot_table(
            index='user_id',
            columns='movie_id',
            values='rating'
        )
    
    def get_movie_features(self) -> pd.DataFrame:
        """
        Extrai features de gênero dos filmes.
        
        Returns:
            DataFrame com features de gênero para cada filme
        """
        if self.movies_df is None:
            self.load_data()
        
        genre_columns = ['unknown', 'action', 'adventure', 'animation',
                        'childrens', 'comedy', 'crime', 'documentary', 'drama',
                        'fantasy', 'film_noir', 'horror', 'musical', 'mystery',
                        'romance', 'sci_fi', 'thriller', 'war', 'western']
        
        # Filtrar apenas colunas de gênero que existem
        available_genres = [col for col in genre_columns if col in self.movies_df.columns]
        
        return self.movies_df[['movie_id'] + available_genres].set_index('movie_id')
    
    def get_statistics(self) -> Dict:
        """
        Retorna estatísticas dos dados.
        
        Returns:
            Dicionário com estatísticas
        """
        if self.ratings_df is None:
            self.load_data()
        
        return {
            'num_users': self.ratings_df['user_id'].nunique(),
            'num_movies': self.ratings_df['movie_id'].nunique(),
            'num_ratings': len(self.ratings_df),
            'avg_rating': self.ratings_df['rating'].mean(),
            'min_rating': self.ratings_df['rating'].min(),
            'max_rating': self.ratings_df['rating'].max(),
            'sparsity': 1 - (len(self.ratings_df) / (self.ratings_df['user_id'].nunique() * self.ratings_df['movie_id'].nunique()))
        }
