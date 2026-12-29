import json
from os import path
from transformers import CLIPConfig
from transformers import AutoConfig
from model_dir import MODEL_DIR, model_path

class Meta:

  def __init__(self):
    if path.exists(model_path("openai_clip")):
      # OpenAI CLIP Models
      self._config = CLIPConfig.from_pretrained(model_path("openai_clip")).to_dict()
    elif path.exists(model_path("openclip")):
      # OpenCLIP Models
      with open(path.join(model_path("openclip"), "config.json")) as config_file:
        self._config = json.load(config_file)
    elif path.exists(model_path("siglip")):
      # SigLip Models
      with open(path.join(model_path("siglip"), "config.json")) as config_file:
        self._config = json.load(config_file)
    elif path.exists(model_path("colpali_engine_model")):
      # ColPali Engine Models
      with open(path.join(model_path("colpali_engine_model"), "config.json")) as config_file:
        self._config = json.load(config_file)
    elif path.exists(model_path("qwen3")):
      with open(path.join(model_path("qwen3"), "config.json")) as config_file:
        self._config = json.load(config_file)
    elif path.exists(model_path("embedding_gemma")):
      # EmbeddingGemma Models
      with open(path.join(model_path("embedding_gemma"), "config.json")) as config_file:
        self._config = json.load(config_file)
    else:
      # Non OpenAI CLIP Models
      self._config = {
        'clip_model':  CLIPConfig.from_pretrained(MODEL_DIR).to_dict(),
      }
      try:
        # try as if it was a regular hf model
        self._config['text_model'] = AutoConfig.from_pretrained(model_path("text")).to_dict()
      except (RuntimeError, TypeError, NameError, Exception, EnvironmentError):
        # now try as if it's a ST CLIP model
        self._config['text_model'] = AutoConfig.from_pretrained(model_path("text", "0_CLIPModel")).to_dict()
    
    self._config = json.loads(json.dumps(self._config, default=str))

  async def get(self):
    return self._config
