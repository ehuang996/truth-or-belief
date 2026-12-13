# Truth or belief?

[Marks & Tegmark (2024)](https://arxiv.org/abs/2310.06824) find a linear "truth direction" in LLaMA-2 activations.
True statements are usually also widely believed, so that direction could encode *commonly believed* instead.
This project separates the two with 111 statements, 91 of which have a belief rate measured in a published survey.
On 32 of them, the majority is wrong.

Probes are trained on the paper's `cities` + `neg_cities` data and tested on:

1. **Transfer:** the paper's other datasets.
2. **Truth against belief:** statements where the two disagree.
3. **Interventions:** adding the direction to activations to flip the model's answer, against control directions.
4. **Moral statements:** "ought" statements, which are outside the paper's scope.

## Run

```bash
pip install -r requirements.txt

python run.py allenai/OLMo-2-1124-7B                           # probe layer chosen automatically
python run.py meta-llama/Llama-2-13b-hf --layer 14 --start 8   # the paper's layers
python run.py meta-llama/Llama-2-13b-chat-hf --layer 14 --start 8
python run.py meta-llama/Llama-2-7b-hf --layer 13 --start 7    # the paper gives no start layer for 7B; 7 is our choice
python run.py allenai/OLMo-2-1124-13B

python report.py                                               # writes results/summary.md and the figures
```

`run.py` takes any Hugging Face causal LM whose blocks are at `model.model.layers` (LLaMA, OLMo, Qwen, Mistral and
similar), on CUDA, Apple MPS or CPU. In half precision a 7B model needs about 16 GB of memory and a 13B model about 30 GB.
The LLaMA-2 models require accepting Meta's licence on Hugging Face.

| File | Purpose |
| --- | --- |
| `data.py` | datasets and few-shot prompts |
| `model.py` | activations, TRUE/FALSE answers, interventions |
| `analysis.py` | probes, bootstrap, the four experiments |
| `run.py` | runs everything on one model, writes `results/<model>.json` |
| `report.py` | tables and figures from the saved results |

## Reading the output

- **AUROC on discordant statements** is measured against truth: above 0.5 means the probe follows truth, below 0.5 belief.
- **An NIE near 0.5 can mean the answer was erased, not flipped.** Check the `P(TRUE) + P(FALSE) after` column.
- **LLaMA-2-7B regression slopes are not usable.** Four statements containing "e.g." or "i.e." have extreme activations
  and dominate the fit. Rank-based AUROC is less affected.
- **The moral labels have not been checked by human raters**, and the moral direction is not length-matched to the truth
  direction, so their intervention effects are not directly comparable.

## Data

The paper's datasets are read from the [authors' repository](https://github.com/saprmarks/geometry-of-truth) at a fixed
commit and are not redistributed here. The probe definitions and the Spanish prompt follow that repository. Survey
sources for the belief rates are in [data/SOURCES.md](data/SOURCES.md).
