# LAYER 2, step 1: load an open-weights model on the Colab GPU (no API cost) and the toolkit module.
import base64, zlib, json, re, random, os, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sentience_eval as se  # the toolkit module in the repo root (no API calls); put it next to this script or on sys.path
MID = globals().get("MID", "Qwen/Qwen2.5-3B-Instruct")  # second family tested: "microsoft/Phi-3.5-mini-instruct"
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float16, device_map="cuda"); model.eval()
NL = model.config.num_hidden_layers
print("model", MID, "layers", NL, "gpu", torch.cuda.get_device_name(0), "instances", len(se.instances()))
