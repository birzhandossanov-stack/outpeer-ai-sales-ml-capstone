"""Draw the labelling sample from anonymised replicas, keeping the earlier 200-case test set independent.

Exclusion: (1) every chat that holds a test case; (2) every replica whose character-n-gram cosine similarity
to any test text is >= 0.8 (near-duplicates in other chats, e.g. forwarded or template messages).
Then: one random replica per chat, near-duplicate keys de-duplicated, seed fixed.
The test-chat list is produced once by matching the 200 test texts to replicas (match_test_chats);
it holds only salted chat keys, no text.

Run: python -m src.real_data.sample --replicas data/real_world/replicas.csv \
        --test-xlsx <200-case workbook> --n 700 --out data/real_world/train_sample_700.csv
"""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 20261202
NEAR_DUP = 0.8


def _norm(x):
    return " ".join(re.sub(r"[<\[][A-Z]+[>\]]", " ", str(x).lower()).split())


def match_test_chats(replicas, test_texts):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    v.fit(pd.concat([replicas.text_anon.map(_norm), pd.Series(test_texts).map(_norm)]))
    sim = (v.transform(replicas.text_anon.map(_norm)) @ v.transform(pd.Series(test_texts).map(_norm)).T).toarray()
    test_chats = set(replicas.chat_key.values[sim.argmax(0)])
    near = sim.max(1) >= NEAR_DUP
    return test_chats, near, sim.max(0)


def draw(replicas, test_chats, near, n, seed=SEED):
    pool = replicas[~replicas.chat_key.isin(test_chats) & ~near]
    pool = pool.sample(frac=1, random_state=seed)
    one = pool.groupby("chat_key", sort=False).head(1).drop_duplicates("dedup_key")
    s = one.head(n).reset_index(drop=True).copy()
    s.insert(0, "case_id", [f"TR-{i + 1:04d}" for i in range(len(s))])
    return s, len(pool), len(one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicas", required=True)
    ap.add_argument("--test-xlsx", required=True)
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = pd.read_csv(a.replicas, keep_default_na=False)
    t = pd.read_excel(a.test_xlsx, sheet_name="Annotation")
    test_chats, near, best = match_test_chats(r, t.anonymized_text.astype(str))
    s, n_pool, n_chats = draw(r, test_chats, near, a.n)
    s.to_csv(a.out, index=False)
    print(f"test chats {len(test_chats)}; test match median {np.median(best):.3f}, <0.75: {(best < 0.75).sum()}; "
          f"near-dup replicas excluded {int(near.sum())}; pool {n_pool}; chats {n_chats}; sample {len(s)}")


if __name__ == "__main__":
    main()
