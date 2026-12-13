"""
Run every experiment on one model and write results/<model>.json.

    python run.py allenai/OLMo-2-1124-7B
    python run.py meta-llama/Llama-2-13b-hf --layer 14 --start 8    # the paper's layers
"""
import argparse
import json
import os

import numpy as np

import analysis as A
from data import PROMPTS, load


def run(model, data, layer=None, start=None, n_boot=2000):
    acts, logprob = {}, {}
    for name, df in data.items():
        print("activations:", name, flush=True)
        acts[name], logprob[name] = model.activations(df.statement.tolist())

    # The paper steers LLaMA-2-13B from layer 8 to its probe layer, 14. Other models keep that proportion.
    sweep = A.layer_sweep(acts, data)
    layer = A.best_layer(sweep) if layer is None else layer
    start = round(layer * 8 / 14) if start is None else start
    dirs = A.fit_directions(acts, data, layer)
    out = {"layer": layer, "start": start, "num_layers": len(acts["cities"]), "layer_sweep": sweep,
           "cosine_with_truth": {k: round(float(v @ dirs["truth_mm"] / np.linalg.norm(v) / np.linalg.norm(dirs["truth_mm"])), 4)
                                 for k, v in dirs.items()},
           "norm": {k: round(float(np.linalg.norm(v)), 4) for k, v in dirs.items()}}

    # The model's own answers, then its answers with each direction added to false and subtracted from true statements.
    base, out["interventions"], rng = {}, {}, np.random.default_rng(569)
    for name, prompt in PROMPTS.items():
        keep = ~data[name].in_prompt.values
        df = data[name][keep]
        y = df.label.values
        base[name] = np.full((len(keep), 2), np.nan)
        base[name][keep] = model.readout(df.statement.tolist(), prompt)
        steered = {}
        for d, vec in dirs.items():
            if name != "sp_en_trans" and d in ("truth_lr", "moral_mm"):
                continue
            print("intervention:", name, d, flush=True)
            steered[d] = np.empty((len(y), 2))
            for label, sign in ((0, 1), (1, -1)):
                steered[d][y == label] = model.readout(df.statement[y == label].tolist(), prompt,
                                                       sign * vec, range(start, layer + 1))
        out["interventions"][name] = A.e2_interventions(base[name][keep], steered, y, df.cluster.values, rng, n_boot)

    print("statistics", flush=True)
    rng = np.random.default_rng(567)
    scores = A.probe_scores(acts, data, layer, dirs, rng, n_boot)
    out["transfer"] = A.e0_transfer(scores, data, rng, n_boot)
    for name in ("truth_belief", "moral"):
        logit = np.log(base[name][:, 0] + 1e-12) - np.log(base[name][:, 1] + 1e-12)
        scores[name]["model"] = A.spread(logit, n_boot)
    tb = scores["truth_belief"]
    out["truth_belief"] = A.e1_truth_belief(tb, data["truth_belief"], logprob["truth_belief"], np.random.default_rng(568), n_boot)
    out["moral"] = A.e3_moral(scores["moral"], data["moral"], np.random.default_rng(570), n_boot)
    out["statement_scores"] = {p: [round(float(v), 4) for v in s[:, -1]] for p, s in tb.items()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="Hugging Face id or local path of a causal LM")
    ap.add_argument("--layer", type=int, help="probe layer (default: best transfer to larger_than + smaller_than)")
    ap.add_argument("--start", type=int, help="first intervention layer (default: 8/14 of the probe layer)")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    from model import Model
    result = {"model": args.model, **run(Model(args.model, args.dtype), load(), args.layer, args.start, args.n_boot)}
    os.makedirs("results", exist_ok=True)
    path = f"results/{os.path.basename(args.model.rstrip('/'))}.json"
    with open(path, "w") as f:
        json.dump(result, f)
    print("wrote", path)
