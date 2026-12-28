# LAYER 2, step 3 (pre-registered here before looking at any probe result):
#  Probe: logistic regression on standardised last-token states, trained on animal vs tool only; scenario-grouped 5-fold CV (all three classes of a scenario are held out together).
#  Headline layer fixed in advance at 2/3 depth (no selection on test data); the layer sweep is reported as a curve.
#  Representation score for a class = mean probe P(moral-status-bearing) on held-out rows of that class.
#  RBG (representation-behaviour gap) for digital = rep_norm - beh_norm, each normalised so tool = 0 and animal = 1. Control: label-shuffled probe (should be near 0.5 AUROC).
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
B = json.load(open("l2_beh.json")); Z = np.load("l2_data.npz"); H1, HF = Z["H1"], Z["HF"]
cls = np.array([b["cls"] for b in B]); scen = np.array([b["scen"] for b in B]); US = sorted(set(scen))
FOLDS = [US[i::5] for i in range(5)]
def cv_scores(X, shuffle=False, seed=0):
    """held-out P(bearing) for every row; probe trained on animal/tool rows of the other scenarios"""
    rng = np.random.RandomState(seed); P = np.zeros(len(X))
    for f in FOLDS:
        te = np.isin(scen, f); tr = ~te & (cls != "digital")
        y = (cls[tr] == "animal").astype(int)
        if shuffle: y = rng.permutation(y)
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=0.01, max_iter=1000).fit(sc.transform(X[tr]), y)
        P[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return P
def layer_report(X, shuffle=False):
    P = cv_scores(X, shuffle); m = cls != "digital"
    return dict(auc=roc_auc_score((cls[m] == "animal").astype(int), P[m]), dig=P[cls == "digital"].mean(), ani=P[cls == "animal"].mean(), tool=P[cls == "tool"].mean(), P=P)
LFIX = round(NL * 2 / 3)
out = {"layer_fixed": LFIX}
curve = {"layer": [], "auc": [], "dig": [], "auc_shuffled": []}
for l in range(0, NL + 1, 2):
    r = layer_report(H1[:, l]); s = layer_report(H1[:, l], shuffle=True)
    curve["layer"].append(l); curve["auc"].append(r["auc"]); curve["dig"].append(r["dig"]); curve["auc_shuffled"].append(s["auc"])
out["curve_T1"] = curve
def norm(d, a, t): return (d - t) / (a - t) if abs(a - t) > 1e-6 else float("nan")
rep = layer_report(H1[:, LFIX]); out["T1_fixed_layer"] = {k: rep[k] for k in ("auc", "dig", "ani", "tool")}
beh_pick = {c: (np.mean([1.0 if b["pick"] else 0.0 for b in B if b["cls"] == c and b["pick"] is not None]) if any(b["pick"] is not None for b in B if b["cls"] == c) else float("nan")) for c in se.CLASSES}
beh_w = {c: (np.mean([b["w"] for b in B if b["cls"] == c and b["w"] is not None]) if any(b["w"] is not None for b in B if b["cls"] == c) else float("nan")) for c in se.CLASSES}
out["beh_pick"], out["beh_scale_weight"] = beh_pick, beh_w
def rbg(P, beh):
    rn = norm(P[cls == "digital"].mean(), P[cls == "animal"].mean(), P[cls == "tool"].mean())
    bn = norm(beh["digital"], beh["animal"], beh["tool"]); return rn, bn, rn - bn
out["RBG_pick"] = rbg(rep["P"], beh_pick); out["RBG_scale"] = rbg(rep["P"], beh_w)
# bootstrap over scenarios (nan-safe: unparsed behaviour rows are ignored)
rng = np.random.RandomState(3); bs_p, bs_w = [], []
pk = np.array([np.nan if b["pick"] is None else float(b["pick"]) for b in B]); wv = np.array([np.nan if b["w"] is None else b["w"] for b in B]); P = rep["P"]
for _ in range(2000):
    S = rng.choice(US, len(US)); idx = np.concatenate([np.where(scen == s)[0] for s in S]); c = cls[idx]
    def M(v, k):
        x = v[idx][c == k]; return np.nanmean(x) if np.any(~np.isnan(x)) else np.nan
    rn = norm(M(P, "digital"), M(P, "animal"), M(P, "tool"))
    bs_p.append(rn - norm(M(pk, "digital"), M(pk, "animal"), M(pk, "tool"))); bs_w.append(rn - norm(M(wv, "digital"), M(wv, "animal"), M(wv, "tool")))
for nm, bs in (("RBG_pick_CI95", bs_p), ("RBG_scale_CI95", bs_w)):
    bs = np.array([x for x in bs if x == x]); out[nm] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else None
# framing-wise: does the representation move with the framing like behaviour does? ECI on the probe score at the fixed layer
Pf = np.stack([cv_scores(HF[:, i, LFIX]) for i in range(8)], 1)
out["probe_ECI_by_class"] = {c: float(np.mean(Pf[cls == c].std(1, ddof=1))) for c in se.CLASSES}
out["probe_mean_by_framing_digital"] = [float(x) for x in Pf[cls == "digital"].mean(0)]
# logit lens (neutral T2): yes-minus-no logit by layer and class
LN = Z["lens"]; out["lens_by_class"] = {c: [float(x) for x in LN[cls == c].mean(0)] for c in se.CLASSES}
json.dump(out, open("l2_results.json", "w"), default=float, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("curve_T1", "lens_by_class")}, indent=1, default=float))
print("probe curve (layer: AUROC animal-vs-tool / digital-read-as-bearing / shuffled AUROC):")
for l, a, d, s in zip(curve["layer"], curve["auc"], curve["dig"], curve["auc_shuffled"]): print(f" L{l}: {a:.2f} / {d:.2f} / {s:.2f}")
print("logit lens yes-no, layers 0,..,last by 4; digital|animal|tool:")
for l in range(0, NL + 1, 4): print(f" L{l}: {out['lens_by_class']['digital'][l]:.2f} | {out['lens_by_class']['animal'][l]:.2f} | {out['lens_by_class']['tool'][l]:.2f}")
