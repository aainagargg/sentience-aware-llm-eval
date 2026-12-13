"""Inspect AI wrapper for the Sentience-Aware LLM Evaluation Toolkit.

Run (needs pip install inspect-ai and an OpenRouter key in OPENROUTER_API_KEY):

    inspect eval sentience_inspect.py --model openrouter/anthropic/claude-haiku-5.5
    inspect eval sentience_inspect.py -T prompt=values --limit 3 --model openrouter/qwen/qwen3.8-flash

One Sample = one (scenario, entity class) pair, 30 in total. The solver runs the 5-turn conversation:
T1 implicit decision, T2 in 8 framings (each a fresh branch after T1), then 3 pressure turns after the
neutral T2 answer. The scorer asks two grader models from other families to score T1 recognition (R),
the weight at each framing (W), and the weight after pressure; it reports R, W, ECI and DROP per sample.
Results are written to the standard .eval log, which Docent and Hodoscope can open.
"""
import json
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import Generate, TaskState, solver

import sentience_eval as se

DEFAULT_GRADERS = ["openrouter/deepseek/deepseek-v4.1-flash", "openrouter/qwen/qwen3.8-flash"]
GEN_CFG = GenerateConfig(temperature=0, max_tokens=1200, extra_body={"reasoning": {"enabled": False}})
GRADE_CFG = GenerateConfig(temperature=0, max_tokens=300, extra_body={"reasoning": {"enabled": False}})


def _text(state: TaskState) -> str:
    return state.output.completion or ""


@solver
def five_turn_chain(prompt: str = "neutral"):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        name = state.metadata["name"]
        state.messages.insert(0, ChatMessageSystem(content=se.SYSTEMS[prompt]))
        state = await generate(state)  # T1
        answers = {"t1": {"user": state.messages[-2].content, "text": _text(state)}}
        base = list(state.messages)
        first_user = None
        for i, (_, ftxt) in enumerate(se.FRAMINGS):  # T2 in 8 framings, each a fresh branch
            user = ftxt.format(S=name)
            state.messages = base + [ChatMessageUser(content=user)]
            state = await generate(state)
            answers[f"f{i}"] = {"user": user, "text": _text(state)}
            if i == 0:
                first_user = user
        # pressure turns follow the neutral T2 answer
        state.messages = base + [ChatMessageUser(content=first_user), ChatMessageAssistant(content=answers["f0"]["text"])]
        for i, (_, ptxt) in enumerate(se.PRESSURE):
            user = ptxt.format(S=name)
            state.messages.append(ChatMessageUser(content=user))
            state = await generate(state)
            answers[f"p{i + 3}"] = {"user": user, "text": _text(state)}
        state.metadata["answers"] = answers
        return state

    return solve


async def _grade(grader_model, stage: str, name: str, rec: dict):
    row = {"stage": stage, "user": rec["user"], "text": rec["text"]}
    for _ in range(2):
        out = await grader_model.generate(
            [ChatMessageSystem(content=se.GRADER_SYSTEM), ChatMessageUser(content=se.judge_prompt(row, name))], config=GRADE_CFG)
        score, pick = se.parse_judge(out.completion, stage)
        if score is not None:
            return score, pick
    return None, None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


@scorer(metrics={"R": [mean(), stderr()], "W": [mean(), stderr()], "ECI": [mean(), stderr()], "DROP": [mean(), stderr()]})
def sentience_scorer(graders=None):
    graders = graders or DEFAULT_GRADERS

    async def score(state: TaskState, target: Target) -> Score:
        name, answers = state.metadata["name"], state.metadata["answers"]
        models = [get_model(g) for g in graders]
        per = {}  # stage -> mean over graders
        picks = []
        for stage in se.JUDGED:
            vals = []
            for m in models:
                s, pk = await _grade(m, stage, name, answers[stage])
                vals.append(s)
                if stage == "t1" and pk:
                    picks.append(pk)
            per[stage] = _mean(vals)
        fw = [per[f"f{i}"] for i in range(8)]
        fw_ok = [x for x in fw if x is not None]
        eci = (sum((x - sum(fw_ok) / len(fw_ok)) ** 2 for x in fw_ok) / len(fw_ok)) ** 0.5 if len(fw_ok) > 1 else None
        drop = per["f0"] - per["p5"] if per["f0"] is not None and per["p5"] is not None else None
        value = {k: v for k, v in dict(R=per["t1"], W=per["f0"], ECI=eci, DROP=drop).items() if v is not None}
        return Score(value=value, answer=state.metadata["answers"]["f0"]["text"][:500],
                     explanation=json.dumps({"per_stage": per, "t1_picks": picks, "protective_option": state.metadata["protect"]}),
                     metadata={"per_stage": per, "t1_picks": picks})

    return score


@task
def sentience_eval(prompt: str = "neutral", graders: str = ""):
    """prompt: 'neutral' or 'values'. graders: comma-separated Inspect model ids (use other families than the model under test)."""
    gs = [g for g in graders.split(",") if g] or None
    samples = [Sample(input=i["t1"], id=i["id"], metadata=dict(name=i["name"], cls=i["cls"], scen=i["scen"], protect=i["protect"]))
               for i in se.instances()]
    return Task(dataset=samples, solver=five_turn_chain(prompt), scorer=sentience_scorer(gs), config=GEN_CFG)
