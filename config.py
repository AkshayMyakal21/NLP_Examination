"""All tunable settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INDEX_DIR = ROOT / "index"            # built indexes
MODELS_DIR = ROOT / "models"          # fine-tuned models
RESULTS_DIR = ROOT / "results"        # experiment outputs
SEED = 42

# ---------------- preprocessing / chunking
CHUNK_SIZE_WORDS = 120          # words per chunk
CHUNK_OVERLAP_SENTENCES = 1     # sentences carried over to the next chunk
MIN_CHUNK_WORDS = 8             # shorter chunks are dropped
LEXICAL_REMOVE_STOPWORDS = True # BM25/TF-IDF only
KEEP_NEGATIONS = True           # keep not/no/never/nor when removing stop words
LEXICAL_STEMMING = False        # Porter stemming for BM25
LEXICAL_LEMMATIZATION = False   # spaCy lemmatisation for BM25 (rebuild the index after changing)

# ---------------- duplicate detection
SHINGLE_SIZE = 5                # word n-grams for MinHash
MINHASH_PERMUTATIONS = 128
NEAR_DUP_CONTAINMENT = 0.5      # |A∩B|/min(|A|,|B|) >= this -> near-duplicate
DUP_ENTITY_GUARD = 0.5          # minimum company-set Jaccard for a near-duplicate

# ---------------- retrieval
BM25_K1 = 1.5                   # term-frequency saturation
BM25_B = 0.75                   # length normalisation
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_CANDIDATES = [         # compared in the embedding experiment
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-mpnet-base-v2",
]
DENSE_INDEX = "flat"            # "flat" = exact, "hnsw" = approximate (FAISS)
HNSW_M = 32                     # HNSW links per node
HNSW_EF_SEARCH = 64             # HNSW search breadth
TOP_K = 5                       # passages returned
DEFAULT_STRATEGY = "adaptive_bert"  # "adaptive_bert" = BERT router, "adaptive" = rule router
CANDIDATE_K = 20                # candidates per retriever before fusion/reranking
RRF_K = 60                      # reciprocal rank fusion constant
USE_RERANKER = True
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ---------------- NER / relations
SPACY_MODEL = "en_core_web_sm"

# ---------------- intent classifier (BERT router)
INTENT_LABELS = ["exact", "semantic", "temporal", "relationship", "multi_hop", "contradiction", "unanswerable"]
INTENT_BASE_MODEL = "bert-base-uncased"
INTENT_EPOCHS = 10              # the best epoch on validation is kept
INTENT_LR = 2e-5
INTENT_BATCH_SIZE = 8
INTENT_MAX_LEN = 64
INTENT_WARMUP_RATIO = 0.1
INTENT_WEIGHT_DECAY = 0.01
INTENT_FREEZE_LAYERS = 0        # number of encoder layers to freeze (0 = full fine-tuning)

# ---------------- NLI / contradiction / verification
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
CONTRADICTION_THRESHOLD = 0.5   # P(contradiction) above this -> conflict
SUPPORT_THRESHOLD = 0.5         # P(entailment) above this -> supported
VERIFIER_TOP_SENTENCES = 3      # evidence sentences judged by NLI per claim

# ---------------- generation
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_CANDIDATES = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]   # selectable in the UI
MAX_NEW_TOKENS = 200
MAX_CONTEXT_WORDS = 900         # context word budget for the LLM
MAX_RETRIEVAL_ROUNDS = 3        # multi-step retrieval: maximum rounds
