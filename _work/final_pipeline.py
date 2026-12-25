"""Pipeline final (avant mise en notebook) : VSM, LSI, WordNet+VSM sur LISA."""
from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords
from nltk.corpus import wordnet as wn
from nltk.stem import PorterStemmer
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA = Path(__file__).resolve().parents[1] / "data"
STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
TOKEN_RE = re.compile(r"[a-z]+")
WN_POS = {"N": wn.NOUN, "V": wn.VERB, "J": wn.ADJ, "R": wn.ADV}


# ------------------------------------------------------------------ data
def load_documents():
    parts = sorted(p for p in DATA.iterdir() if re.fullmatch(r"LISA\d\.\d{3}", p.name))
    text = "\n".join(p.read_text(encoding="latin-1") for p in parts)
    blocks = re.split(r"(?m)^Document\s+(\d+)\s*$", text)
    docs = {}
    for i in range(1, len(blocks), 2):
        doc_id = int(blocks[i])
        if doc_id in docs:
            continue
        content = re.sub(r"(?m)^\*+\s*$", "", blocks[i + 1])
        title, _, abstract = content.partition("\n\n")
        docs[doc_id] = {
            "doc_id": doc_id,
            "title": " ".join(title.split()),
            "abstract": " ".join(abstract.split()),
        }
    df = pd.DataFrame(list(docs.values()))
    df["text"] = df["title"] + ". " + df["abstract"]
    return df


def load_queries():
    raw = (DATA / "LISA.QUE").read_text(encoding="latin-1")
    queries, qid, buf = [], None, []
    for line in raw.splitlines():
        s = line.strip()
        if re.fullmatch(r"\d{1,3}", s):
            if qid is not None:
                queries.append((qid, " ".join(" ".join(buf).replace("#", " ").split())))
            qid, buf = int(s), []
        elif qid is not None:
            buf.append(s)
    if qid is not None:
        queries.append((qid, " ".join(" ".join(buf).replace("#", " ").split())))
    return pd.DataFrame(queries, columns=["query_id", "text"])


def load_qrels():
    tokens = [int(x) for x in (DATA / "LISARJ.NUM").read_text().split()]
    qrels, pos = {}, 0
    while pos < len(tokens):
        qid, n = tokens[pos], tokens[pos + 1]
        qrels[qid] = set(tokens[pos + 2 : pos + 2 + n])
        pos += 2 + n
    return qrels


# ------------------------------------------------------------------ text
def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def preprocess(text):
    return [STEMMER.stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) >= 2]


# ------------------------------------------------------------------ models
class VSM:
    def __init__(self, min_df=2):
        self.vectorizer = TfidfVectorizer(
            analyzer=preprocess, lowercase=False, token_pattern=None, min_df=min_df
        )
        self.X = None
        self.doc_ids = None
        self._idf = None
        self._vocab = None

    def fit(self, docs):
        self.X = self.vectorizer.fit_transform(docs["text"])
        self.doc_ids = docs["doc_id"].to_numpy()
        self._idf = self.vectorizer.idf_
        self._vocab = self.vectorizer.vocabulary_
        return self

    def query_vector(self, text):
        return self.vectorizer.transform([text])

    def weighted_query_vector(self, weights):
        vec = np.zeros(len(self._vocab))
        for term, w in weights.items():
            j = self._vocab.get(term)
            if j is not None:
                vec[j] += w * self._idf[j]
        n = np.linalg.norm(vec)
        if n:
            vec /= n
        return vec.reshape(1, -1)

    def search(self, qvec):
        scores = self.X @ qvec.T
        scores = scores.toarray().ravel() if hasattr(scores, "toarray") else np.asarray(scores).ravel()
        return np.argsort(-scores, kind="stable")


class LSI:
    def __init__(self, vsm, n_components=1200):
        self.vsm = vsm
        self.n_components = n_components
        self.svd = TruncatedSVD(n_components=n_components, random_state=42, n_iter=7)
        self.docs_latent = None

    def fit(self):
        self.docs_latent = self.svd.fit_transform(self.vsm.X)
        return self

    def variance_curve(self):
        return np.cumsum(self.svd.explained_variance_ratio_)

    def rank(self, query_vec, k):
        # on tronque puis on renormalise : indispensable pour les ablations k < n_components
        d = normalize(self.docs_latent[:, :k])
        q = normalize(self.svd.transform(query_vec)[:, :k])
        scores = np.asarray(d @ q.T).ravel()
        return np.argsort(-scores, kind="stable")


def expand_wordnet(text, alpha=0.4, max_terms=15, max_df_ratio=0.10):
    """Poids VSM des termes : comptage requete (1) + synonymes/hyperonymes WordNet (alpha)."""
    base = Counter(preprocess(text))
    weights = {t: float(c) for t, c in base.items()}

    raw_tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    tagged = pos_tag(raw_tokens)
    seen = set()
    candidates = {}
    for tok, tag in tagged:
        if tok in STOPWORDS or len(tok) < 3 or tok in seen:
            continue
        seen.add(tok)
        wn_pos = WN_POS.get(tag[0])
        if wn_pos is None:
            continue
        synsets = wn.synsets(tok, pos=wn_pos)[:1]  # premier sens = sens le plus frequent
        for synset in synsets:
            pairs = [(lemma.name(), alpha) for lemma in synset.lemmas()[:4]]
            for hyper in synset.hypernyms()[:1]:  # hyperonymes directs, poids reduit
                pairs += [(lemma.name(), alpha * 0.6) for lemma in hyper.lemmas()[:4]]
            for name, w in pairs:
                for sub in tokenize(name.replace("_", " ")):
                    if sub in STOPWORDS or len(sub) < 3:
                        continue
                    stem = STEMMER.stem(sub)
                    if stem in weights:
                        continue
                    candidates[stem] = max(candidates.get(stem, 0.0), w)

    idf = EXPANDER_IDF
    dfs = EXPANDER_DF
    n_docs = EXPANDER_NDOCS
    filtered = {
        t: w for t, w in candidates.items()
        if t in idf and dfs.get(t, 0) / n_docs <= max_df_ratio
    }
    top = dict(sorted(filtered.items(), key=lambda kv: -idf.get(kv[0], 0.0))[:max_terms])
    weights.update(top)
    return weights


# ------------------------------------------------------------------ evaluation
def precision_at_k(ranking, rel, k):
    return len(set(ranking[:k]) & rel) / k


def recall_at_k(ranking, rel, k):
    return len(set(ranking[:k]) & rel) / len(rel)


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def average_precision(ranking, rel):
    hits, total = 0, 0.0
    for i, doc in enumerate(ranking, 1):
        if doc in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def evaluate(run, qrels, ks=(1, 3, 5, 10, 20, 50, 100)):
    rows = []
    for qid, rel in qrels.items():
        rank = run[qid]
        row = {"query_id": qid, "AP": average_precision(rank, rel)}
        for k in ks:
            row[f"P@{k}"] = precision_at_k(rank, rel, k)
            row[f"R@{k}"] = recall_at_k(rank, rel, k)
        row["R@100"] = row["R@100"]
        row["F1@10"] = f1(row["P@10"], row["R@10"])
        row["F1@100"] = f1(row["P@100"], row["R@100"])
        rows.append(row)
    perq = pd.DataFrame(rows).set_index("query_id")
    summary = {"MAP": perq["AP"].mean()}
    for k in ks:
        summary[f"P@{k}"] = perq[f"P@{k}"].mean()
        summary[f"R@{k}"] = perq[f"R@{k}"].mean()
    summary["P@100"] = perq["P@100"].mean()
    summary["R@100"] = perq["R@100"].mean()
    summary["F1@10"] = perq["F1@10"].mean()
    summary["F1@100"] = perq["F1@100"].mean()
    return perq, summary


def main():
    t0 = time.time()
    docs, queries, qrels = load_documents(), load_queries(), load_qrels()
    print(f"docs={len(docs)} queries={len(queries)} qrels={sum(map(len, qrels.values()))}")

    global EXPANDER_IDF, EXPANDER_DF, EXPANDER_NDOCS
    vsm = VSM().fit(docs)
    vocab = vsm.vectorizer.vocabulary_
    idf_arr = vsm.vectorizer.idf_
    EXPANDER_IDF = {t: float(idf_arr[j]) for t, j in vocab.items()}
    X = vsm.X.tocsc()
    EXPANDER_DF = {t: int((X[:, j] > 0).sum()) for t, j in vocab.items()}
    EXPANDER_NDOCS = len(docs)
    print("vocab", len(vocab), "idf range", idf_arr.min(), idf_arr.max())

    lsi = LSI(vsm, 1200).fit()
    var = lsi.variance_curve()
    k80 = int(np.argmax(var >= 0.80) + 1)
    print("k80", k80, "var", var[k80 - 1])

    runs = {"VSM": {}, "LSI": {}, "LSI-300": {}, "WordNet+VSM": {}}
    qe_examples = {}
    for _, q in queries.iterrows():
        qv = vsm.query_vector(q.text)
        runs["VSM"][q.query_id] = vsm.doc_ids[vsm.search(qv)].tolist()
        runs["LSI"][q.query_id] = vsm.doc_ids[lsi.rank(qv, k80)].tolist()
        runs["LSI-300"][q.query_id] = vsm.doc_ids[lsi.rank(qv, 300)].tolist()
        w = expand_wordnet(q.text)
        runs["WordNet+VSM"][q.query_id] = vsm.doc_ids[vsm.search(vsm.weighted_query_vector(w))].tolist()
        if q.query_id in (1, 9):
            qe_examples[q.query_id] = {k: round(v, 2) for k, v in w.items() if v < 1}

    print("\nExpansion examples:")
    for qid, ex in qe_examples.items():
        print(qid, ex)

    perq = {}
    summaries = {}
    for name, run in runs.items():
        pq, s = evaluate(run, qrels)
        perq[name], summaries[name] = pq, s
    table = pd.DataFrame(summaries).T
    cols = ["MAP", "R@100", "P@10", "P@100", "F1@10", "F1@100", "P@1", "P@3", "P@5", "P@20", "P@50"]
    print("\n", table[cols].round(4).to_string())
    print("\nP@k 1..10")
    for name, run in runs.items():
        vals = [np.mean([precision_at_k(run[qid], rel, k) for qid, rel in qrels.items()]) for k in range(1, 11)]
        print(name, [round(v, 3) for v in vals])

    print("\nWilcoxon:")
    for a, b in [("VSM", "LSI"), ("VSM", "WordNet+VSM"), ("LSI", "WordNet+VSM")]:
        stat, p = wilcoxon(perq[a]["AP"], perq[b]["AP"])
        print(f"{a} vs {b}: stat={stat:.1f} p={p:.4f}")

    print("\nAP deltas QE-VSM (top/bottom):")
    d = (perq["WordNet+VSM"]["AP"] - perq["VSM"]["AP"]).sort_values()
    print(d.head(5).round(3).to_string())
    print(d.tail(5).round(3).to_string())

    print("\nLSI sensitivity:")
    for k in (50, 100, 200, 300, 500, 800, 1000, 1200):
        run = {qid: vsm.doc_ids[lsi.rank(vsm.query_vector(queries.loc[queries.query_id == qid, "text"].iloc[0]), k)].tolist() for qid in qrels}
        _, s = evaluate(run, qrels)
        print(f"k={k:4d} MAP={s['MAP']:.4f} P@10={s['P@10']:.4f} var={var[k-1]:.3f}")
    print("elapsed", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
