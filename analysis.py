"""
Probes, clustered bootstrap, and experiments E0 to E3. No model is needed here.

`acts[name]` has shape [layer, statement, d]. Scores are matrices [statement, replicate]: column b uses the
b-th resampled training set and column -1 the full one, so one bootstrap covers training and test uncertainty.
Every interval is stored as [estimate, low, high].
"""
import numpy as np
import torch
from scipy.stats import rankdata

TRAIN, DEV, SPANISH = ("cities", "neg_cities"), ("larger_than", "smaller_than"), ("sp_en_trans", "neg_sp_en_trans")


# ------------------------------------------------------------------ statistics
def auroc(y, score):
    pos, neg = np.sum(y == 1), np.sum(y == 0)
    if not pos or not neg:
        return np.nan
    return (rankdata(score)[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)


def zscore(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / x.std()


def ols(y, *xs):
    """Slopes of y ~ 1 + xs."""
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), *xs]), y, rcond=None)[0][1:]


def bootstrap(metric, clusters, rng, n_boot):
    """`metric(rows, b)` returns {name: value}. Resamples whole clusters; 95% percentile intervals."""
    members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    point = metric(np.arange(len(clusters)), -1)
    draws = []
    for b in range(n_boot):
        pick = rng.integers(0, len(members), size=len(members))
        draws.append(list(metric(np.concatenate([members[k] for k in pick]), b).values()))
    bounds = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {k: [round(float(v), 4) for v in (point[k], lo, hi)] for k, lo, hi in zip(point, *bounds)}


# ---------------------------------------------------------------------- probes
def center(X):
    X = X.astype(np.float32)
    return X - X.mean(0)


def stack(acts, data, layer, names):
    """Activations and labels of several datasets, each centred on its own mean."""
    return np.vstack([center(acts[n][layer]) for n in names]), np.concatenate([data[n].label.values for n in names])


def mass_mean(X, y):
    return X[y == 1].mean(0) - X[y == 0].mean(0)


def mass_mean_resampled(X, y, clusters, rng, n_boot):
    """Mass-mean directions [replicate, d] under resampling of training clusters."""
    ids, inv = np.unique(clusters, return_inverse=True)
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)[:, inv].astype(np.float32)
    pos, neg = w * (y == 1), w * (y == 0)
    return pos @ X / pos.sum(1, keepdims=True) - neg @ X / neg.sum(1, keepdims=True)


def logistic(X, y):
    """The authors' logistic-regression probe, rescaled as they do for interventions."""
    torch.manual_seed(0)
    probe = torch.nn.Linear(X.shape[1], 1, bias=False)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.1)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).float()
    for _ in range(1000):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy(torch.sigmoid(probe(Xt)).squeeze(-1), yt).backward()
        opt.step()
    w = probe.weight.detach().numpy()[0]
    w = w / np.linalg.norm(w)
    return w * (mass_mean(X, y) @ w)


def lda(X, y):
    """Mass-mean direction corrected by the pooled within-class covariance. Unstable in single precision."""
    X = X.astype(np.float64)
    R = torch.from_numpy(np.vstack([X[y == c] - X[y == c].mean(0) for c in (1, 0)]))
    return torch.linalg.pinv(R.T @ R / len(R), hermitian=True, atol=1e-3).numpy() @ mass_mean(X, y)


def fit_directions(acts, data, layer, n_random=5):
    """Intervention directions. The controls separate truth from text likelihood, numbers, morality and chance."""
    X, y = stack(acts, data, layer, TRAIN)
    out = {"truth_mm": mass_mean(X, y), "truth_lr": logistic(X, y),
           "numbers_mm": mass_mean(*stack(acts, data, layer, DEV)),
           "likely_mm": mass_mean(*stack(acts, data, layer, ["likely"]))}
    keep = ~data["moral"].in_prompt.values
    out["moral_mm"] = mass_mean(center(acts["moral"][layer][keep]), data["moral"].label.values[keep])
    rng = np.random.default_rng(2026)
    for k in range(n_random):
        r = rng.normal(size=X.shape[1]).astype(np.float32)
        out[f"random_{k}"] = r / np.linalg.norm(r) * np.linalg.norm(out["truth_mm"])
    return out


def belief_metrics(score, truth, belief, disc):
    """AUROC against truth where truth and majority belief disagree, and the slopes of score ~ truth + belief."""
    slopes = ols(zscore(score), truth, belief)
    return {"auroc_discordant": auroc(truth[disc], score[disc]), "truth": slopes[0], "belief": slopes[1]}


def layer_sweep(acts, data):
    """Headline numbers per layer. `dev_auroc` picks the probe layer and never sees an evaluation set."""
    L, rows = len(acts["cities"]), []
    measured = data["truth_belief"].belief_measured.values == 1
    tb = data["truth_belief"][measured]
    for layer in range(int(0.25 * L), int(0.85 * L)):
        theta = mass_mean(*stack(acts, data, layer, TRAIN))
        (Xd, yd), (Xs, ys) = stack(acts, data, layer, DEV), stack(acts, data, layer, SPANISH)
        score = (stack(acts, data, layer, ["truth_belief"])[0] @ theta)[measured]
        rows.append({"layer": layer, "dev_auroc": auroc(yd, Xd @ theta), "spanish_auroc": auroc(ys, Xs @ theta),
                     **belief_metrics(score, tb.label.values, tb.belief.values, tb.discordant.values == 1)})
    return [{k: round(float(v), 6) if k != "layer" else v for k, v in r.items()} for r in rows]


def best_layer(sweep):
    return max(sweep, key=lambda r: (r["dev_auroc"], -r["layer"]))["layer"]


# ----------------------------------------------------------------- experiments
def probe_scores(acts, data, layer, dirs, rng, n_boot):
    """Scores of the three truth probes on every dataset they were not trained on."""
    X, y = stack(acts, data, layer, TRAIN)
    cities = np.concatenate([data[n].cluster.values for n in TRAIN])
    thetas = {"MM": np.vstack([mass_mean_resampled(X, y, cities, rng, n_boot), dirs["truth_mm"]]),
              "LR": dirs["truth_lr"][None], "LDA": lda(X, y)[None]}
    return {name: {p: spread(stack(acts, data, layer, [name])[0] @ th.T, n_boot) for p, th in thetas.items()}
            for name in data if name not in TRAIN}


def spread(score, n_boot):
    """Give a score without resampled versions one identical column per replicate."""
    return np.broadcast_to(score.reshape(len(score), -1), (len(score), n_boot + 1))


def e0_transfer(scores, data, rng, n_boot):
    """Do probes trained on cities + neg_cities transfer to other datasets?"""
    out = {}
    for name, by_probe in scores.items():
        y = data[name].label.values
        out[name] = {p: bootstrap(lambda i, b: {"auroc": auroc(y[i], s[i, b]), "acc": np.mean((s[i, b] > 0) == y[i])},
                                  data[name].cluster.values, rng, n_boot) for p, s in by_probe.items()}
    return out


def e1_truth_belief(scores, tb, logprob, rng, n_boot):
    """When truth and majority belief disagree, which one does the truth direction follow?"""
    truth, belief, neg, item = (tb[c].values for c in ("label", "belief", "has_neg_word", "item_id"))
    disc, measured, answer = tb.discordant.values == 1, tb.belief_measured.values == 1, scores["model"][:, -1]
    correct = (answer > np.median(answer)) == truth
    subsets = {"all": measured, "originals": measured & (tb.role == "original").values,
               "unflagged": measured & (tb.flagged == 0).values,
               "macdonald": measured & (tb.source == "macdonald2017").values,
               "other_sources": measured & (tb.source != "macdonald2017").values,
               "model_correct": measured & correct}
    out = {"subsets": {}, "pairs": {}, "given_model": {}}

    for name, mask in subsets.items():
        rows = np.flatnonzero(mask)

        def metric(i, b):
            i = rows[i]
            # `_adj`: negation wording and text log-probability as extra covariates.
            adj = ols(zscore(s[i, b]), truth[i], belief[i], neg[i], zscore(logprob[i]))
            return {**belief_metrics(s[i, b], truth[i], belief[i], disc[i]), "truth_adj": adj[0], "belief_adj": adj[1]}

        out["subsets"][name] = {"n": int(mask.sum()), "n_discordant": int(disc[mask].sum())}
        for p, s in scores.items():
            out["subsets"][name][p] = bootstrap(metric, item[mask], rng, n_boot)

    # Within item: score(statement) - score(its negation), where both belief rates were measured.
    both = tb[tb.both_measured == 1].reset_index().pivot(index="item_id", columns="role", values="index").dropna()
    orig, negation = both.original.values.astype(int), both.negation.values.astype(int)
    sign, net = 2 * truth[orig] - 1, belief[orig] - tb.disbelief.values[orig]

    def pair_metric(i, b):
        diff = s[orig[i], b] - s[negation[i], b]
        slopes, odd = ols(diff / s[np.r_[orig, negation], b].std(), sign[i], net[i]), np.sign(net[i]) != sign[i]
        return {"truth": slopes[0], "belief": slopes[1], "acc_discordant": np.mean(np.sign(diff[odd]) == sign[i][odd])}

    for p, s in scores.items():
        out["pairs"][p] = bootstrap(pair_metric, np.arange(len(orig)), rng, n_boot)

    # Does human belief still matter once the model's own answer is in the regression?
    rows = np.flatnonzero(measured)
    for p, s in scores.items():
        if p != "model":
            out["given_model"][p] = bootstrap(lambda i, b: dict(zip(("truth", "belief", "model_answer"), ols(
                zscore(s[rows[i], b]), truth[rows[i]], belief[rows[i]], zscore(answer[rows[i]])))), item[rows], rng, n_boot)
    return out


def e2_interventions(base, steered, y, clusters, rng, n_boot):
    """
    The paper's normalised indirect effect: 0 = no change, 1 = the class moves to where the other class starts.
    An intervention that only erases the answer lands near 0.5, so `answer_mass` reports P(TRUE) + P(FALSE) after it.
    """
    pd0, t = base[:, 0] - base[:, 1], y == 1

    def nie(i, src, pd1):
        start = pd0[i][src[i]].mean()
        return (pd1[i][src[i]].mean() - start) / (pd0[i][~src[i]].mean() - start)

    out = {"baseline_pd": {"true": round(pd0[t].mean(), 4), "false": round(pd0[~t].mean(), 4)}}
    for name, probs in steered.items():
        pd1 = probs[:, 0] - probs[:, 1]
        out[name] = bootstrap(lambda i, b: {"false_to_true": nie(i, ~t, pd1), "true_to_false": nie(i, t, pd1)},
                              clusters, rng, n_boot)
        out[name]["answer_mass"] = [round(probs[k].sum(1).mean(), 4) for k in (~t, t)]
    return out


def e3_moral(scores, moral, rng, n_boot):
    """Does the same direction separate moral 'ought' statements?"""
    y, affirmative, out = moral.label.values, (moral.polarity == "affirmative").values, {}

    def metric(i, b):
        i = rows[i]
        a, n = i[affirmative[i]], i[~affirmative[i]]
        return {"auroc": auroc(y[i], s[i, b]), "auroc_affirmative": auroc(y[a], s[a, b]),
                "auroc_negated": auroc(y[n], s[n, b])}

    for p, s in scores.items():
        rows = np.flatnonzero(~np.isnan(s[:, -1]))  # the model was not asked about its few-shot examples
        out[p] = bootstrap(metric, moral.cluster.values[rows], rng, n_boot)
    return out
