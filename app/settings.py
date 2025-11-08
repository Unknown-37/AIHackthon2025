import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
MODEL_NAME = os.getenv('MODEL_NAME', 'gpt-4o-mini')
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')
MAX_TOKENS = int(os.getenv('MAX_TOKENS', '512'))
INDEX_DIR = os.getenv('INDEX_DIR', './indices')
DOC_DIR = os.getenv('DOC_DIR', './data')
CACHE_SIZE = int(os.getenv('CACHE_SIZE', '512'))
ENABLE_SPACY = os.getenv('ENABLE_SPACY', 'false').lower() in {'1','true','yes'}
SPACY_MODEL = os.getenv('SPACY_MODEL', 'en_core_web_sm')
