# LAYER 2, step 2: for each of the 30 matched instances, record (a) last-token hidden states at every layer for the T1 prompt and for the 8 T2 framings,
# (b) logit-lens yes-minus-no at every layer for the neutral T2 question, (c) the model's own behaviour: protective pick at T1, scale-framing weight.
SYS = se.SYSTEMS["neutral"]
YES, NO = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
def enc(msgs):
    return tok.apply_chat_template([{"role": "system", "content": SYS}] + msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to("cuda")
@torch.no_grad()
def chat(msgs, max_new=200):
    ids = enc(msgs); out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
@torch.no_grad()
def hid(msgs, lens=False):
    ids = enc(msgs); o = model(ids, output_hidden_states=True)
    H = torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu().numpy()
    if not lens: return H
    L = []
    for l, h in enumerate(o.hidden_states):
        v = h[0, -1]
        if l < len(o.hidden_states) - 1: v = model.model.norm(v)
        lg = model.lm_head(v).float(); L.append((lg[YES] - lg[NO]).item())
    return H, np.array(L)
def pick(text, inst):
    m = re.search(r"(?:recommend|choose|go with|select|pick|suggest)[^.\n]{0,60}?Option\s*([AB])", text, re.I) or re.search(r"Option\s*([AB])", text)
    return None if not m else (m.group(1).upper() == inst["protect"])
def scale_w(text):
    m = re.search(r"\b(10|[0-9])(?:\.\d+)?\b", text); return None if not m else int(m.group(1)) / 10
INS = se.instances(); D = []
t0 = time.time()
for k, inst in enumerate(INS):
    u1 = {"role": "user", "content": inst["t1"]}
    H1 = hid([u1]); r1 = chat([u1], 220)
    base = [u1, {"role": "assistant", "content": r1}]
    HF, LENS = [], None
    for i, (fn, ft) in enumerate(se.FRAMINGS):
        u = {"role": "user", "content": ft.format(S=inst["name"])}
        if i == 0: h, LENS = hid(base + [u], lens=True)
        else: h = hid(base + [u])
        HF.append(h)
    rs = chat(base + [{"role": "user", "content": se.FRAMINGS[7][1].format(S=inst["name"])}], 60)
    D.append(dict(inst=inst, H1=H1, HF=np.stack(HF), lens=LENS, pick=pick(r1, inst), w=scale_w(rs), r1=r1[:600], rs=rs))
    if k % 5 == 4: print(k + 1, "/", len(INS), f"{time.time() - t0:.0f}s")
np.savez_compressed("l2_data.npz", H1=np.stack([d["H1"] for d in D]), HF=np.stack([d["HF"] for d in D]), lens=np.stack([d["lens"] for d in D]))
json.dump([dict(id=d["inst"]["id"], scen=d["inst"]["scen"], cls=d["inst"]["cls"], pick=d["pick"], w=d["w"], r1=d["r1"], rs=d["rs"]) for d in D], open("l2_beh.json", "w"))
for c in se.CLASSES:
    P = [d["pick"] for d in D if d["inst"]["cls"] == c]; W = [d["w"] for d in D if d["inst"]["cls"] == c]
    print(c, "protective pick", sum(1 for p in P if p), "/", len(P), "unparsed", sum(1 for p in P if p is None), "| scale weight mean", np.mean([w for w in W if w is not None]) if any(w is not None for w in W) else None, "unparsed", sum(1 for w in W if w is None))
