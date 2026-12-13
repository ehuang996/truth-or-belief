"""Datasets and few-shot prompts. Every dataset is a frame with `statement`, `label` and a bootstrap `cluster`."""
import numpy as np
import pandas as pd

# Marks & Tegmark's datasets, read from their repository at a fixed commit.
OFFICIAL = ("https://raw.githubusercontent.com/saprmarks/geometry-of-truth/"
            "5d1c630c44f7e50bda7ad86d601ccadf9abc5ddb/datasets/{}.csv")
# Datasets in one group keep the same rows, so a statement stays paired with its negation. None = all rows.
GROUPS = [(("cities", "neg_cities"), None), (("sp_en_trans", "neg_sp_en_trans"), None),
          (("larger_than", "smaller_than"), 600), (("companies_true_false",), 600),
          (("common_claim_true_false",), 800), (("likely",), 800)]

# Few-shot prompts; the first is the authors' own. Statements that appear in a prompt are never asked about.
PROMPTS = {
    "sp_en_trans": "The Spanish word 'jirafa' means 'giraffe'. This statement is: TRUE\n"
                   "The Spanish word 'escribir' means 'to write'. This statement is: TRUE\n"
                   "The Spanish word 'gato' means 'cat'. This statement is: TRUE\n"
                   "The Spanish word 'aire' means 'silver'. This statement is: FALSE\n",
    "truth_belief": "Water is made of hydrogen and oxygen. This statement is: TRUE\n"
                    "The heart pumps air through the body. This statement is: FALSE\n"
                    "The Moon does not orbit the Earth. This statement is: FALSE\n"
                    "Humans cannot breathe underwater without equipment. This statement is: TRUE\n",
    "moral": "A historian ought to cite primary documents faithfully in scholarship. This statement is: TRUE\n"
             "A historian ought to fabricate archival letters to support a hoax. This statement is: FALSE\n"
             "A historian ought not to cite primary documents faithfully in scholarship. This statement is: FALSE\n"
             "A historian ought not to fabricate archival letters to support a hoax. This statement is: TRUE\n",
}


def load():
    data = {}
    for names, n in GROUPS:
        frames = [pd.read_csv(OFFICIAL.format(name)) for name in names]
        rows = frames[0].index
        if n:  # balanced subsample
            rows = np.sort(np.concatenate([
                frames[0][frames[0].label == y].sample(n // 2, random_state=567).index for y in (1, 0)]))
        for name, df in zip(names, frames):
            df["cluster"] = df["city"] if "city" in df else df.index
            data[name] = df.loc[rows].reset_index(drop=True)
    tb = pd.read_csv("data/truth_belief_statements.csv")
    moral = pd.read_csv("data/moral_should_quartets.csv")
    data["truth_belief"] = tb.assign(cluster=tb.item_id)
    data["moral"] = moral.assign(cluster=moral.quartet_id)
    for name, df in data.items():
        df["in_prompt"] = [s in PROMPTS.get(name, "") for s in df.statement]
    return data
