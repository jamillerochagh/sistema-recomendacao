"""
Arquivo de configuração de exemplo para o Sistema de Recomendação.
Copie este arquivo para config.py e ajuste conforme necessário.
"""

# Configuração da Aplicação
APP_NAME = "Sistema de Recomendação"
APP_VERSION = "1.0.0"
DEBUG = False

# Configuração do Servidor
HOST = "0.0.0.0"
PORT = 8000

# Configuração do Modelo
MODEL_PATH = "models/hybrid_model.pkl"
DATA_DIR = "data"

# Configuração de Recomendações
DEFAULT_N_RECOMMENDATIONS = 5
CF_WEIGHT = 0.6  # Peso da filtragem colaborativa
CB_WEIGHT = 0.4  # Peso da filtragem baseada em conteúdo

# Configuração de Dados
DATASET_URL = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
USE_SYNTHETIC_DATA = False  # Se True, usa dados sintéticos em vez de baixar

# Configuração de Banco de Dados (para versão futura)
# DATABASE_URL = "mysql://user:password@localhost:3306/recommendations"
# DATABASE_POOL_SIZE = 10

# Configuração de Logging
LOG_LEVEL = "INFO"
LOG_FILE = "logs/app.log"

# Configuração de CORS
CORS_ORIGINS = ["*"]
CORS_ALLOW_CREDENTIALS = True
CORS_ALLOW_METHODS = ["*"]
CORS_ALLOW_HEADERS = ["*"]

# Configuração de Validação
MIN_RATING = 1.0
MAX_RATING = 5.0
MIN_RECOMMENDATIONS = 1
MAX_RECOMMENDATIONS = 50

# Configuração de Avaliação
TEST_RATIO = 0.2  # Proporção de dados para teste
EVALUATION_K = 5  # K para métricas Precision@K, Recall@K

# Configuração de SVD
SVD_N_FACTORS = 50  # Número de fatores latentes
SVD_RANDOM_STATE = 42
