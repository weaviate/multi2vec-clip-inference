import os

# Directory the model is downloaded to and loaded from. Docker images use the
# default; locally each model can live in its own directory.
MODEL_DIR = os.getenv("MODEL_DIR") or "./models"


def model_path(*parts: str) -> str:
	return os.path.join(MODEL_DIR, *parts)
