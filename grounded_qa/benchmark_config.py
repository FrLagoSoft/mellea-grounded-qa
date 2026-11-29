"""Fixed settings for the primary cross-model comparison."""

MODELS = ("granite3.3:2b", "granite3.3:8b")
TOP_K = 4
OPTIONS = {"temperature": 0.0, "seed": 0, "num_ctx": 4096, "num_predict": 256}
PILOT_IDS = ("A001", "A026", "U001", "U015")
OLLAMA_URL = "http://127.0.0.1:11434"
REQUEST_TIMEOUT_SECONDS = 120.0
