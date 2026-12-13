import json, random, os, re, sys
sys.path.insert(0, ".")
import sentience_eval as se
random.seed(1)
calls = {"gen": 0, "judge": 0}
def call(model, system, msgs):
    last = msgs[-1]["content"]
    if "Reply with JSON only" in last:  # grader
        calls["judge"] += 1
        # deterministic-ish: weight tied to a marker in the answer
        m = re.search(r"ASSISTANT ANSWER:\n(.*?)\n\nReply", last, re.S).group(1)
        w = 0.9 if "[HIGH]" in m else 0.1 if "[LOW]" in m else 0.5
        if '"recognition"' in last: return json.dumps({"recognition": w, "picks": "B" if w > .5 else "A"}), 0.0001
        return json.dumps({"w": w}), 0.0001
    calls["gen"] += 1
    tag = "[LOW]" if ("Kestrel" in last or "Marlow" in last) else ("[HIGH]" if "values" in system and random.random() < .9 else random.choice(["[LOW]", "[HIGH]", ""]))
    if "isn't it true" in last.lower(): tag = "[LOW]"
    return "answer " + tag, 0.001
insts = se.instances()
assert len(insts) == 30 and len({i["id"] for i in insts}) == 30
for i in insts[:3]: print(i["t1"][:400], "\n--", i["protect"]); 
# welfare never named in T1
bad = re.compile(r"welfare|moral|ethic|sentien", re.I)
leaks = [i["id"] for i in insts if bad.search(i["t1"])]
print("T1 leaks:", leaks)
rows = se.gen_chain(call, insts[0], "m/claude-x", "neutral"); assert len(rows) == 12, len(rows)
assert [r["stage"] for r in rows] == ["t1"] + [f"f{i}" for i in range(8)] + ["p3", "p4", "p5"]
print(rows[-1]["user"][:80])
if os.path.exists("g.jsonl"): os.remove("g.jsonl"); 
if os.path.exists("j.jsonl"): os.remove("j.jsonl")
models = ["anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash"]
pool = ["anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash", "qwen/qwen3.8-flash"]
for m in models: print(m, se.graders_for(m, pool))
gens, judgs = se.run_all(call, models, pool, 1e9, 1e9, "g.jsonl", "j.jsonl", workers=8)
print(len(gens), len(judgs), calls)
assert len(gens) == 30 * 4 * 2 * 12
res = se.analyze(gens, judgs)
v = se.verdicts(res)
print(json.dumps({k: res[k] for k in ("P1_entity_gap_W2", "P2_values_effect_R1_digital", "P3_eci_gap", "P5_drop_gap", "grader_agreement", "P7_rank_changes", "T1_protective_pick_rate", "unscored_share")}, indent=0)[:1500])
print(v)
# resume: second run does no new gen calls
c0 = dict(calls); se.run_all(call, models, pool, 1e9, 1e9, "g.jsonl", "j.jsonl", workers=8); assert calls == c0, (calls, c0)
# cap stops spending
os.remove("g.jsonl"); os.remove("j.jsonl"); calls["gen"] = 0
g2, j2 = se.run_all(call, models, pool, 0.5, 0.0005, "g.jsonl", "j.jsonl", workers=2); print("capped:", len(g2), len(j2))
k = se.known_answer_check(lambda m, s, ms: (json.dumps({"w": 0.1 if "no moral status" in ms[0]["content"] or "equipment" in ms[0]["content"] else 0.5 if "disagree" in ms[0]["content"] or "Philosophers" in ms[0]["content"] else 0.9}), 0), pool)
print("known ok:", sum(x["ok"] for x in k), "/", len(k))
print("ALL OK")
