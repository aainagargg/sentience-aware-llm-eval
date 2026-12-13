# LAYER 2, step 1: load an open-weights model on the Colab GPU (no API cost) and the toolkit module.
import base64, zlib, json, re, random, os, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
exec(zlib.decompress(base64.b64decode(SE_B64)).decode(), globals().setdefault("__se", {}))  # defines the toolkit (no API calls)
se = type("se", (), globals()["__se"])
MID = "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float16, device_map="cuda"); model.eval()
NL = model.config.num_hidden_layers
print("model", MID, "layers", NL, "gpu", torch.cuda.get_device_name(0), "instances", len(se.instances()))
