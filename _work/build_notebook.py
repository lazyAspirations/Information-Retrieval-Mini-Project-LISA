"""Construit le notebook final du mini-projet IR (LISA)."""
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parents[1] / "mini_projet_RI_LISA.ipynb"
cells = []


def md(text: str):
    cells.append(new_markdown_cell(text.strip()))


def code(text: str):
    cells.append(new_code_cell(text.strip()))


# =============================================================================
md(r"""
# Mini-projet de Recherche d'Information
## Évaluation comparative de VSM, LSI et WordNet+VSM sur la collection **LISA**

**Benchmark :** LISA (*Library and Information Science Abstracts*) — 5 999 documents, 35 requêtes, 379 jugements de pertinence.  
**Tâche :** recherche ad hoc avec pertinence binaire (pertinent / non pertinent).  
**Méthodes comparées :** modèle vectoriel (VSM TF-IDF), indexation sémantique latente (LSI), extension de requête avec WordNet puis VSM.  
**Mesures :** rappel, précision, F-mesure, P@k en faisant varier *k*, MAP.

> **Pourquoi LISA ?** Le sujet impose un benchmark différent de Cranfield. LISA est une collection classique mais peu utilisée dans les projets étudiants (beaucoup choisissent CISI, CACM, Medline ou 20 Newsgroups). Son domaine — la bibliothéconomie et les sciences de l'information — est éloigné de l'aérodynamique de Cranfield, sa taille reste raisonnable pour un ordinateur portable, et elle fournit des jugements de pertinence officiels. C'est donc un bon compromis entre originalité, faisabilité et rigueur expérimentale.

| Critère | LISA (choisi) | Cranfield (exemple du cours) |
|---|---|---|
| Domaine | Bibliothéconomie, sciences de l'information | Aérodynamique |
| Documents | 5 999 documents uniques (titres + résumés) | 1 400 documents |
| Requêtes | 35 | 225 |
| Jugements de pertinence | 379 (≈ 10,8 documents pertinents / requête) | — |
| Intérêt | Domaine et vocabulaire différents, collection peu vue | Connue de tous les étudiants |

**Plan du notebook**

1. Chargement et exploration du benchmark LISA
2. Prétraitement du texte
3. Les trois modèles : VSM, LSI, WordNet + VSM
4. Protocole d'évaluation et implémentation des mesures
5. Résultats, tests statistiques et analyses de sensibilité
6. Discussion, limites et conclusion
7. Reproductibilité

> **À compléter avant le rendu :** nom et prénom de l'étudiant·e, nom du cours, date.
""")

# =============================================================================
md(r"""
## 1. Le benchmark LISA

### 1.1 Provenance

La collection est distribuée par l'université de Glasgow (IDOM) :  
<https://ir.dcs.gla.ac.uk/resources/test_collections/lisa/>

D'après le fichier `README` d'origine, elle a été construite par Peter Willett (université de Sheffield) à partir de la base **Library and Information Science Abstracts** de 1982. Elle contient 6 004 documents (titre + résumé) et 35 requêtes rédigées par des étudiants de master en 1983. Les jugements de pertinence ont été obtenus par des recherches manuelles dans les versions imprimées de LISA, complétées par des recherches en ligne.

> **Licence :** les données sont fournies pour la recherche, **pas pour être vendues**. Elles restent la propriété de la Library Association (1982).

### 1.2 Particularités de l'archive

Le fichier `lisa.tar.gz` distribué n'est pas parfait :

- il contient **6 003 blocs `Document`** alors que le README annonce 6 004 documents ;
- **4 identifiants sont dupliqués** (1998, 1999, 2000, 2001) : ce sont des copies de documents déjà présents ;
- **5 identifiants sont absents** (1993 à 1997) du fichier distribué.

Après déduplication, on obtient **5 999 documents uniques**. Vérification importante : **aucun identifiant absent n'apparaît dans les jugements de pertinence**, donc l'évaluation reste valide. Ces contrôles sont effectués dans la cellule de chargement.

### 1.3 Jugements de pertinence

Le fichier `LISARJ.NUM` contient les jugements corrigés (le fichier `LISA.REL` est signalé comme ancien et incorrect dans le README). Le format est le suivant : `identifiant_requête`, `nombre_de_documents_pertinents`, puis la liste des identifiants. On utilise une pertinence binaire : un document est soit pertinent, soit non pertinent.

> **Limite importante :** le README estime que **80 % environ** des documents pertinents ont été identifiés. Les valeurs absolues de rappel et de MAP sont donc indicatives ; elles ne doivent pas être comparées directement à celles obtenues sur Cranfield ou sur une collection aux jugements exhaustifs.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Imports et configuration générale
# ---------------------------------------------------------------------------
import re
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from nltk import pos_tag, word_tokenize
from nltk.corpus import stopwords
from nltk.corpus import wordnet as wn
from nltk.stem import PorterStemmer
from scipy.stats import wilcoxon
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

RANDOM_STATE = 42

pd.set_option("display.max_colwidth", 140)
pd.set_option("display.width", 170)

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})

# Le notebook est supposé être lancé depuis le dossier du projet.
PROJECT_DIR = Path.cwd()
if not (PROJECT_DIR / "data").exists() and (PROJECT_DIR.parent / "data").exists():
    PROJECT_DIR = PROJECT_DIR.parent

DATA_DIR = PROJECT_DIR / "data"
FIG_DIR = PROJECT_DIR / "figures"
RESULT_DIR = PROJECT_DIR / "resultats"
for folder in (DATA_DIR, FIG_DIR, RESULT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

COLORS = {
    "VSM": "#1f77b4",
    "LSI": "#ff7f0e",
    "WordNet+VSM": "#2ca02c",
}

print("Dossier du projet :", PROJECT_DIR)
print("Figures           :", FIG_DIR)
print("Résultats         :", RESULT_DIR)
""")

# =============================================================================
code(r"""
# Ressources NLTK nécessaires (téléchargement silencieux si elles manquent).
NLTK_PACKAGES = [
    "wordnet",
    "omw-1.4",
    "stopwords",
    "punkt",
    "punkt_tab",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
]
for package in NLTK_PACKAGES:
    nltk.download(package, quiet=True)

print("Ressources NLTK prêtes :", ", ".join(NLTK_PACKAGES))
""")

# =============================================================================
code(r"""
# Téléchargement automatique de la collection si le dossier data/ est absent.
LISA_URL = "https://ir.dcs.gla.ac.uk/resources/test_collections/lisa/lisa.tar.gz"
required_files = ["LISA.QUE", "LISARJ.NUM", "LISA0.001"]

if not all((DATA_DIR / name).exists() for name in required_files):
    archive = DATA_DIR / "lisa.tar.gz"
    print("Téléchargement de la collection LISA...")
    urllib.request.urlretrieve(LISA_URL, archive)
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(DATA_DIR, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(DATA_DIR)
    print("Extraction terminée.")
else:
    print("Collection déjà présente dans", DATA_DIR)
""")

# =============================================================================
md(r"""
### 1.4 Parsing des trois fichiers

Trois fichiers sont utilisés :

- **documents** : `LISA0.001` à `LISA5.850` (fichiers numérotés, à concaténer). Chaque document commence par `Document <id>`, suivi du titre, d'une ligne vide, du résumé, puis d'une ligne d'astérisques ;
- **requêtes** : `LISA.QUE` (un identifiant sur une ligne, puis le texte terminé par `#`) ;
- **pertinence** : `LISARJ.NUM` (format décrit en 1.3).

L'encodage des fichiers d'origine est `latin-1`.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Fonctions de parsing
# ---------------------------------------------------------------------------
def parse_documents(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    \"\"\"Lit et concatène les fichiers LISAx.yyy, puis renvoie un DataFrame.\"\"\"
    parts = sorted(
        p for p in data_dir.iterdir() if re.fullmatch(r"LISA\d\.\d{3}", p.name)
    )
    raw = "\n".join(p.read_text(encoding="latin-1") for p in parts)
    blocks = re.split(r"(?m)^Document\s+(\d+)\s*$", raw)

    documents = {}
    for i in range(1, len(blocks), 2):
        doc_id = int(blocks[i])
        if doc_id in documents:  # doublons 1998-2001 : on garde la première copie
            continue
        content = re.sub(r"(?m)^\*+\s*$", "", blocks[i + 1])
        title, _, abstract = content.partition("\n\n")
        documents[doc_id] = {
            "doc_id": doc_id,
            "title": " ".join(title.split()),
            "abstract": " ".join(abstract.split()),
        }

    df = pd.DataFrame(list(documents.values()))
    df["text"] = df["title"] + ". " + df["abstract"]
    return df


def parse_queries(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    \"\"\"Lit LISA.QUE et renvoie (query_id, texte).\"\"\"
    raw = (data_dir / "LISA.QUE").read_text(encoding="latin-1")
    queries, current_id, buffer = [], None, []

    for line in raw.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"\d{1,3}", stripped):
            if current_id is not None:
                text = " ".join(" ".join(buffer).replace("#", " ").split())
                queries.append({"query_id": current_id, "text": text})
            current_id, buffer = int(stripped), []
        elif current_id is not None:
            buffer.append(stripped)

    if current_id is not None:
        text = " ".join(" ".join(buffer).replace("#", " ").split())
        queries.append({"query_id": current_id, "text": text})

    return pd.DataFrame(queries)


def parse_qrels(data_dir: Path = DATA_DIR) -> dict[int, set[int]]:
    \"\"\"Lit LISARJ.NUM : qid, nb_pertinents, puis les identifiants.\"\"\"
    tokens = [int(x) for x in (data_dir / "LISARJ.NUM").read_text().split()]
    qrels, position = {}, 0
    while position < len(tokens):
        qid, n_relevant = tokens[position], tokens[position + 1]
        qrels[qid] = set(tokens[position + 2 : position + 2 + n_relevant])
        position += 2 + n_relevant
    assert position == len(tokens), "Format inattendu dans LISARJ.NUM"
    return qrels


# ---------------------------------------------------------------------------
# Contrôles sur l'archive avant déduplication
# ---------------------------------------------------------------------------
parts = sorted(p for p in DATA_DIR.iterdir() if re.fullmatch(r"LISA\d\.\d{3}", p.name))
raw_corpus = "\n".join(p.read_text(encoding="latin-1") for p in parts)
all_ids = [int(x) for x in re.findall(r"(?m)^Document\s+(\d+)\s*$", raw_corpus)]
id_counts = Counter(all_ids)
duplicates = sorted(i for i, c in id_counts.items() if c > 1)
missing = sorted(set(range(1, max(all_ids) + 1)) - set(all_ids))

print(f"Blocs Document lus      : {len(all_ids)}")
print(f"Identifiants dupliqués  : {duplicates}")
print(f"Identifiants absents    : {missing}")

docs = parse_documents()
queries = parse_queries()
qrels = parse_qrels()

print(f"\nDocuments uniques       : {len(docs)}")
print(f"Requêtes                : {len(queries)}")
print(f"Jugements de pertinence : {sum(len(v) for v in qrels.values())}")

# Vérifications de cohérence
assert len(docs) == 5999
assert len(queries) == 35
assert set(qrels) == set(queries["query_id"])
missing_qrel_docs = sorted({d for rel in qrels.values() for d in rel} - set(docs["doc_id"]))
print("Documents jugés absents de la collection :", missing_qrel_docs)
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Statistiques descriptives et exemples
# ---------------------------------------------------------------------------
docs["n_words"] = docs["text"].str.split().str.len()
queries["n_words"] = queries["text"].str.split().str.len()
rel_per_query = pd.Series({qid: len(rel) for qid, rel in qrels.items()})

stats = pd.DataFrame(
    [
        ("Documents uniques", f"{len(docs):,}".replace(",", " ")),
        ("Requêtes", f"{len(queries)}"),
        ("Jugements de pertinence", f"{rel_per_query.sum()}"),
        ("Pertinents par requête (moyenne)", f"{rel_per_query.mean():.2f}"),
        ("Pertinents par requête (min – max)", f"{rel_per_query.min()} – {rel_per_query.max()}"),
        ("Mots bruts par document (médiane)", f"{docs['n_words'].median():.0f}"),
        ("Mots par requête (moyenne)", f"{queries['n_words'].mean():.1f}"),
    ],
    columns=["Indicateur", "Valeur"],
).set_index("Indicateur")

display(stats)

print("\nExemples de documents :")
sample_docs = docs[["doc_id", "title", "abstract"]].head(3).copy()
sample_docs["abstract"] = sample_docs["abstract"].str.slice(0, 210) + "…"
display(sample_docs)

print("\nExemples de requêtes :")
sample_queries = queries.head(3).copy()
sample_queries["text"] = sample_queries["text"].str.slice(0, 190) + "…"
display(sample_queries)

print("\nDistribution du nombre de documents pertinents par requête :")
display(rel_per_query.describe().to_frame().T.round(2))
""")

# =============================================================================
md(r"""
## 2. Prétraitement du texte

Le pipeline est volontairement classique, afin que la comparaison porte sur les **modèles** et non sur des astuces de prétraitement :

1. **minuscules** ;
2. **tokenisation alphabétique** avec l'expression régulière `[a-z]+` : les chiffres et la ponctuation sont supprimés ; les traits d'union coupent les termes (`non-users` → `non`, `users`) ;
3. **suppression des stopwords anglais** de NLTK ;
4. **suppression des tokens de longueur inférieure à 2** ;
5. **racinisation de Porter** (`libraries` → `librari`, `computerised` → `computeris`).

La racinisation est préférée à la lemmatisation pour le VSM : elle est rapide et rapproche les variantes morphologiques. WordNet, en revanche, travaille sur les formes fléchies : l'extension de requête est donc effectuée **avant** la racinisation, puis les termes ajoutés sont racinés pour être projetés dans le même espace que les documents.

Le vocabulaire est ensuite filtré par `min_df=2` dans le vectoriseur TF-IDF : un terme doit apparaître dans au moins deux documents. Cela élimine les fautes de frappe et les termes ultra-rares, sans perte notable sur cette collection.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Tokenisation, stopwords et racinisation
# ---------------------------------------------------------------------------
STOPWORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()
TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str) -> list[str]:
    \"\"\"Tokenisation alphabétique simple, en minuscules.\"\"\"
    return TOKEN_RE.findall(text.lower())


def preprocess(text: str) -> list[str]:
    \"\"\"Pipeline VSM : tokens utiles + racinisation Porter.\"\"\"
    return [
        STEMMER.stem(token)
        for token in tokenize(text)
        if token not in STOPWORDS and len(token) >= 2
    ]


# Vocabulaire et fréquences après prétraitement
term_counts = Counter()
for text in docs["text"]:
    term_counts.update(preprocess(text))

docs["n_terms"] = docs["text"].map(lambda t: len(preprocess(t)))

print(f"Mots par document (après prétraitement) : moyenne = {docs['n_terms'].mean():.1f}, "
      f"médiane = {docs['n_terms'].median():.0f}")
print(f"Vocabulaire brut (tokens alphabétiques) : {len(set(tokenize(' '.join(docs['text'])))):,} termes")
print(f"Vocabulaire après stopwords + Porter    : {len(term_counts):,} termes")
print("Le vectoriseur TF-IDF appliquera ensuite min_df=2 (section 3.1).")

example = "The management, operation, and services of most libraries is inefficient."
print("\nExemple de prétraitement")
print("  brut      :", tokenize(example))
print("  nettoyé   :", preprocess(example))

top_terms = pd.DataFrame(term_counts.most_common(15), columns=["Terme (stem)", "Fréquence"])
display(top_terms)
""")

# =============================================================================
md(r"""
## 3. Les trois modèles

### 3.1 Modèle vectoriel (VSM) avec TF-IDF

Chaque document est représenté par un vecteur de poids TF-IDF :

$$
w(t,d) = tf(t,d) \times idf(t), \qquad
idf(t) = \ln\left(\frac{1+N}{1+df(t)}\right) + 1
$$

où $tf(t,d)$ est le nombre d'occurrences du terme $t$ dans le document $d$, $df(t)$ le nombre de documents contenant $t$, et $N$ le nombre total de documents. Les vecteurs documents sont normalisés en norme L2, ce qui permet d'utiliser le **cosinus** comme similarité :

$$
\cos(d,q) = \frac{d \cdot q}{\lVert d \rVert_2 \, \lVert q \rVert_2}
$$

La requête est projetée avec le même vectoriseur (donc les mêmes poids IDF), puis les documents sont classés par similarité décroissante. C'est le modèle de référence du cours.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Modèle vectoriel (VSM)
# ---------------------------------------------------------------------------
class VSM:
    def __init__(self, min_df: int = 2):
        self.vectorizer = TfidfVectorizer(
            analyzer=preprocess,
            lowercase=False,
            token_pattern=None,
            min_df=min_df,
        )
        self.X = None
        self.doc_ids = None

    def fit(self, documents: pd.DataFrame):
        self.X = self.vectorizer.fit_transform(documents["text"])
        self.doc_ids = documents["doc_id"].to_numpy()
        return self

    def query_vector(self, text: str):
        \"\"\"Vecteur TF-IDF de la requête, normalisé L2 par sklearn.\"\"\"
        return self.vectorizer.transform([text])

    def weighted_query_vector(self, weights: dict[str, float]):
        \"\"\"Vecteur de requête construit à partir de poids explicites.

        Les poids sont multipliés par l'IDF du terme, exactement comme dans le
        vectoriseur TF-IDF. Sert à l'extension WordNet : les termes de base ont
        un poids 1, les termes ajoutés un poids alpha < 1.
        \"\"\"
        vocabulary = self.vectorizer.vocabulary_
        idf = self.vectorizer.idf_
        vector = np.zeros(len(vocabulary))

        for term, weight in weights.items():
            index = vocabulary.get(term)
            if index is not None:
                vector[index] += weight * idf[index]

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm
        return vector.reshape(1, -1)

    def search(self, query_vector):
        \"\"\"Renvoie les indices des documents triés par similarité décroissante.

        Les scores sont arrondis à 12 décimales pour neutraliser les micro-
        différences d'arithmétique flottante et garantir des ex æquo stables.
        \"\"\"
        scores = self.X @ query_vector.T
        scores = (
            scores.toarray().ravel()
            if hasattr(scores, "toarray")
            else np.asarray(scores).ravel()
        )
        scores = np.round(scores, 12)
        return np.argsort(-scores, kind="stable")


vsm = VSM(min_df=2).fit(docs)
vocab_size = len(vsm.vectorizer.vocabulary_)
density = vsm.X.nnz / (vsm.X.shape[0] * vsm.X.shape[1])

print(f"Vocabulaire final       : {vocab_size:,} termes".replace(",", " "))
print(f"Matrice documents-termes : {vsm.X.shape[0]:,} × {vsm.X.shape[1]:,}".replace(",", " "))
print(f"Termes non nuls par doc  : {vsm.X.nnz / vsm.X.shape[0]:.1f} en moyenne")
print(f"Densité de la matrice    : {density:.4%}")
""")

# =============================================================================
md(r"""
### 3.2 Indexation sémantique latente (LSI)

LSI applique une **décomposition en valeurs singulières** (SVD) tronquée à la matrice documents-termes $X$ :

$$
X \approx U_k \Sigma_k V_k^\top
$$

Les documents sont projetés dans un espace de dimension $k$ : $D_k = U_k \Sigma_k$. Une requête est projetée avec le même opérateur (« fold-in ») : $q_k = q^\top U_k$. On calcule ensuite le cosinus dans cet espace latent.

L'idée est de faire émerger des associations entre termes qui co-occupent les mêmes contextes, et donc de mieux retrouver des documents qui utilisent un vocabulaire différent. En contrepartie, la réduction de dimension peut supprimer des termes rares mais très discriminants.

**Choix de $k$.** On retient le plus petit $k$ tel que la **variance expliquée cumulée atteigne 80 %**, seuil usuel qui conserve l'essentiel de l'information tout en réduisant fortement la dimension. On vérifie ensuite la sensibilité des résultats à $k$ (section 5.4), notamment pour la plage classique 100–300.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# LSI : SVD tronquée + projection des documents et des requêtes
# ---------------------------------------------------------------------------
class LSI:
    def __init__(self, vsm: VSM, n_components: int = 1200):
        self.vsm = vsm
        self.n_components = n_components
        self.svd = TruncatedSVD(
            n_components=n_components,
            random_state=RANDOM_STATE,
            n_iter=7,
        )
        self.docs_latent = None

    def fit(self):
        # On conserve les vecteurs non normalisés : la normalisation est faite
        # après troncature à k, ce qui est indispensable pour les ablations.
        self.docs_latent = self.svd.fit_transform(self.vsm.X)
        return self

    def variance_curve(self):
        return np.cumsum(self.svd.explained_variance_ratio_)

    def rank(self, query_vector, k: int):
        docs = normalize(self.docs_latent[:, :k])
        query = normalize(self.svd.transform(query_vector)[:, :k])
        scores = np.round(np.asarray(docs @ query.T).ravel(), 12)
        return np.argsort(-scores, kind="stable")


lsi = LSI(vsm, n_components=1200).fit()
variance = lsi.variance_curve()

if variance[-1] >= 0.80:
    k_lsi = int(np.argmax(variance >= 0.80) + 1)
else:  # sécurité si la collection changeait
    k_lsi = lsi.n_components

print(f"Dimensions initiales          : {vsm.X.shape[1]:,}".replace(",", " "))
print(f"Dimensions latentes conservées : {k_lsi:,}".replace(",", " "))
print(f"Variance expliquée            : {variance[k_lsi - 1]:.2%}")
print(f"Réduction de dimension        : ×{vsm.X.shape[1] / k_lsi:.1f}")

fig, ax = plt.subplots(figsize=(8, 4))
x_k = np.arange(1, len(variance) + 1)
ax.plot(x_k, variance * 100, color="#333333", lw=1.8, label="Variance expliquée cumulée")
ax.axhline(80, color="crimson", ls="--", lw=1, label="Seuil de 80 %")
ax.axvline(k_lsi, color="crimson", ls=":", lw=1)
ax.scatter([k_lsi], [variance[k_lsi - 1] * 100], color="crimson", zorder=5)
ax.annotate(
    f"k = {k_lsi}\n({variance[k_lsi - 1]:.1%})",
    xy=(k_lsi, variance[k_lsi - 1] * 100),
    xytext=(max(50, k_lsi * 0.55), 58),
    arrowprops=dict(arrowstyle="->", color="crimson", lw=1),
    color="crimson",
    fontsize=9,
)
ax.set_xlabel("Nombre de dimensions latentes $k$")
ax.set_ylabel("Variance expliquée cumulée (%)")
ax.set_title("Choix de $k$ pour LSI : seuil de 80 % de variance")
ax.set_xlim(1, len(variance))
ax.set_ylim(0, 100)
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "lsi_variance.png", bbox_inches="tight")
plt.show()
""")

# =============================================================================
md(r"""
### 3.3 Extension de requête avec WordNet, puis VSM

WordNet est une base lexicale organisant les mots en **synsets** (ensembles de synonymes) reliés par des relations sémantiques. L'extension de requête vise à ajouter des termes absents de la requête mais proches sémantiquement, afin de réduire le **fossé lexical** entre la requête et les documents.

La procédure implémentée est la suivante :

1. tokenisation de la requête et **étiquetage grammatical** (POS tagging) ;
2. pour chaque nom, verbe, adjectif ou adverbe, sélection du **premier synset** de WordNet (sens le plus fréquent) ;
3. ajout des **synonymes** du synset (jusqu'à 4) avec un poids $\alpha = 0{,}4$ ;
4. ajout des **hyperonymes directs** (jusqu'à 4), avec un poids réduit $0{,}6\alpha = 0{,}24$ ;
5. filtrage : on ne garde que les termes présents dans le vocabulaire de la collection et dont la fréquence documentaire est inférieure à 10 % (pour éviter les termes trop génériques) ;
6. limitation à **15 termes ajoutés** par requête, sélectionnés par IDF décroissant ;
7. les termes ajoutés sont racinés, puis la requête est représentée comme en 3.1 : poids de base = nombre d'occurrences, poids ajoutés = $\alpha$, le tout multiplié par l'IDF et normalisé L2.

> **Limite méthodologique :** le premier sens de WordNet n'est pas nécessairement le sens dans la requête, surtout dans un domaine spécialisé. Par exemple, `store` (mémoire associative) est interprété comme « magasin » et `architecture` (architecture machine) comme « ouvrage d'architecture ». Ces deux ajouts sont heureusement écartés par le filtre de fréquence, mais d'autres cas passent : `charging` (facturation) est rattaché au sens « attaquer », `novel` (nouveau) à `fresh`, `also` à `besides`. C'est une source classique de **dérive de requête** (*query drift*), analysée en section 5.5.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Extension de requête WordNet
# ---------------------------------------------------------------------------
WN_POS = {"N": wn.NOUN, "V": wn.VERB, "J": wn.ADJ, "R": wn.ADV}


class WordNetExpander:
    def __init__(
        self,
        vsm: VSM,
        alpha: float = 0.4,
        max_lemmas: int = 4,
        max_terms: int = 15,
        max_df_ratio: float = 0.10,
    ):
        self.vocab = vsm.vectorizer.vocabulary_
        self.idf = {
            term: float(vsm.vectorizer.idf_[index])
            for term, index in self.vocab.items()
        }
        X = vsm.X.tocsc()
        self.df = {
            term: int((X[:, index] > 0).sum())
            for term, index in self.vocab.items()
        }
        self.n_docs = X.shape[0]
        self.alpha = alpha
        self.max_lemmas = max_lemmas
        self.max_terms = max_terms
        self.max_df_ratio = max_df_ratio

    def _collect(self, text: str):
        \"\"\"Construit les termes de base et les candidats d'extension.\"\"\"
        base = Counter(preprocess(text))
        raw_tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
        tagged = pos_tag(raw_tokens)

        candidates = {}
        rows = []
        seen = set()

        for token, tag in tagged:
            if token in STOPWORDS or len(token) < 3 or token in seen:
                continue
            seen.add(token)

            wn_pos = WN_POS.get(tag[0])
            if wn_pos is None:
                continue

            synsets = wn.synsets(token, pos=wn_pos)[:1]  # premier sens
            if not synsets:
                continue
            synset = synsets[0]

            pairs = [(lemma.name(), self.alpha) for lemma in synset.lemmas()[: self.max_lemmas]]
            # L'ordre de hypernyms() dépend du processus : on trie par nom de
            # synset pour garantir des résultats reproductibles.
            hypernyms = sorted(synset.hypernyms(), key=lambda s: s.name())
            for hypernym in hypernyms[:1]:
                pairs += [
                    (lemma.name(), self.alpha * 0.6)
                    for lemma in hypernym.lemmas()[: self.max_lemmas]
                ]

            added = []
            for name, weight in pairs:
                for sub_token in tokenize(name.replace("_", " ")):
                    if sub_token in STOPWORDS or len(sub_token) < 3:
                        continue
                    stem = STEMMER.stem(sub_token)
                    if stem in base or self.vocab.get(stem) is None:
                        continue
                    if self.df.get(stem, 0) / self.n_docs > self.max_df_ratio:
                        continue
                    if stem not in candidates:
                        candidates[stem] = weight
                    item = (stem, round(weight, 2))
                    if item not in added:
                        added.append(item)

            if added:
                rows.append(
                    {
                        "terme": token,
                        "POS": tag,
                        "synset": synset.name(),
                        "définition": synset.definition()[:110],
                        "termes ajoutés": ", ".join(f"{s} ({w:.2f})" for s, w in added[:8])
                        + ("…" if len(added) > 8 else ""),
                    }
                )

        return base, candidates, rows

    def expand(self, text: str) -> dict[str, float]:
        \"\"\"Renvoie les poids VSM : base (comptage) + meilleurs candidats (alpha).\"\"\"
        base, candidates, _ = self._collect(text)
        best = dict(
            sorted(
                candidates.items(),
                key=lambda item: (-self.idf.get(item[0], 0.0), item[0]),
            )[: self.max_terms]
        )
        return {**base, **best}

    def explain(self, text: str, only_terms=None) -> pd.DataFrame:
        \"\"\"Tableau lisible des sens choisis et des termes ajoutés.\"\"\"
        _, _, rows = self._collect(text)
        table = pd.DataFrame(rows)
        if table.empty:
            return table
        if only_terms is not None:
            wanted = {t.lower() for t in only_terms}
            table = table[table["terme"].isin(wanted)]
        return table.reset_index(drop=True)


expander = WordNetExpander(vsm)
qe_weights = {
    row.query_id: expander.expand(row.text)
    for row in queries.itertuples()
}
n_added = [
    len(qe_weights[qid]) - len(set(preprocess(text)))
    for qid, text in zip(queries["query_id"], queries["text"])
]
print(f"Termes ajoutés par requête : moyenne = {np.mean(n_added):.1f}, "
      f"min = {min(n_added)}, max = {max(n_added)}")
""")

# =============================================================================
code(r"""
# Quelques exemples concrets d'extension (et de dérive de requête)
examples = [
    (1, ["architecture", "store", "memory", "novel", "also"]),
    (2, ["studies", "papers", "user", "libraries"]),
    (9, ["charging", "philosophy", "particular"]),
]

for qid, terms in examples:
    text = queries.loc[queries["query_id"] == qid, "text"].iloc[0]
    display(Markdown(f"**Requête {qid}** — inspection de : `{', '.join(terms)}`"))
    display(expander.explain(text, only_terms=terms))
""")

# =============================================================================
code(r"""
# Le premier sens proposé par WordNet, indépendamment du filtrage de fréquence.
# Cela illustre la difficulté de désambiguïsation dans un domaine spécialisé.
print("Premier sens WordNet (sens le plus fréquent) :")
for term, pos in [
    ("store", wn.NOUN),
    ("architecture", wn.NOUN),
    ("charging", wn.VERB),
    ("novel", wn.ADJ),
    ("also", wn.ADV),
]:
    synset = wn.synsets(term, pos=pos)[0]
    print(f"  {term:13s} -> {synset.name():18s} | {synset.definition()}")
""")

# =============================================================================
md(r"""
## 4. Protocole d'évaluation

### 4.1 Notations

Pour une requête $q$ :

- $Rel(q)$ : ensemble des documents jugés pertinents ;
- $Top_k(q)$ : les $k$ premiers documents renvoyés par le système ;
- $rel_i$ : vaut 1 si le document au rang $i$ est pertinent, 0 sinon.

Les mesures sont calculées **par requête**, puis **moyennées sur les 35 requêtes** (macro-moyenne).

### 4.2 Mesures

**Précision à $k$ :**

$$
P@k(q) = \frac{1}{k}\sum_{i=1}^{k} rel_i
$$

**Rappel à $k$ :**

$$
R@k(q) = \frac{|Top_k(q) \cap Rel(q)|}{|Rel(q)|}
$$

**F-mesure :**

$$
F_1 = \frac{2PR}{P+R}
$$

On reporte $F_1@10$ (compromis à un seuil opérationnel courant) et $F_1@100$.

**Average Precision (AP) et Mean Average Precision (MAP) :**

$$
AP(q) = \frac{1}{|Rel(q)|}\sum_{i \,:\, rel_i=1} P@i
\qquad\qquad
MAP = \frac{1}{|Q|}\sum_{q \in Q} AP(q)
$$

La MAP utilise le **classement complet** : chaque document pertinent rencontré contribue à la précision moyenne, quel que soit son rang.

### 4.3 Choix des seuils

- **Rappel et F1** : calculés à $k=100$. Toutes les requêtes ont au plus 53 documents pertinents, donc $R@100$ peut atteindre 1. Un rappel « complet » (sur tout le classement) vaudrait 1 pour tous les systèmes et ne serait pas discriminant.
- **P@k** : tracé pour $k=1$ à $100$, avec un tableau aux valeurs $k \in \{1, 3, 5, 10, 20, 50, 100\}$.
- **MAP** : measure principale de synthèse, insensible au choix d'un seuil.

### 4.4 Test statistique

Les moyennes peuvent masquer une forte variabilité entre requêtes. On applique un **test de Wilcoxon signé** sur les AP appariées par requête (VSM vs LSI, VSM vs WordNet+VSM), avec un seuil $\alpha = 0{,}05$. Ce test ne suppose pas la normalité et compare les rangs des différences.
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Implémentation des mesures
# ---------------------------------------------------------------------------
def precision_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranking[:k]) & relevant) / k


def recall_at_k(ranking: list[int], relevant: set[int], k: int) -> float:
    return len(set(ranking[:k]) & relevant) / len(relevant)


def f1_score(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def average_precision(ranking: list[int], relevant: set[int]) -> float:
    hits, cumulative = 0, 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            hits += 1
            cumulative += hits / rank
    return cumulative / len(relevant)


def evaluate(run, qrels, ks=(1, 3, 5, 10, 20, 50, 100)):
    \"\"\"Renvoie les métriques par requête et leur moyenne.\"\"\"
    rows = []
    for qid, relevant in qrels.items():
        ranking = run[qid]
        row = {"query_id": qid, "AP": average_precision(ranking, relevant)}
        for k in ks:
            row[f"P@{k}"] = precision_at_k(ranking, relevant, k)
            row[f"R@{k}"] = recall_at_k(ranking, relevant, k)
        row["F1@10"] = f1_score(row["P@10"], row["R@10"])
        row["F1@100"] = f1_score(row["P@100"], row["R@100"])
        rows.append(row)

    per_query = pd.DataFrame(rows).set_index("query_id")
    summary = {"MAP": per_query["AP"].mean()}
    for k in ks:
        summary[f"P@{k}"] = per_query[f"P@{k}"].mean()
        summary[f"R@{k}"] = per_query[f"R@{k}"].mean()
    summary["F1@10"] = per_query["F1@10"].mean()
    summary["F1@100"] = per_query["F1@100"].mean()
    return per_query, summary


def mean_precision_at_k(run, qrels, max_k: int = 100) -> np.ndarray:
    \"\"\"Courbe P@k moyenne pour k = 1..max_k.\"\"\"
    return np.array(
        [
            np.mean(
                [precision_at_k(run[qid], rel, k) for qid, rel in qrels.items()]
            )
            for k in range(1, max_k + 1)
        ]
    )


print("Fonctions d'évaluation définies.")
""")

# =============================================================================
md(r"""
## 5. Résultats

### 5.1 Classements des trois systèmes

On calcule les classements complets des 5 999 documents pour chacune des 35 requêtes, avec les trois modèles. Pour WordNet, on réutilise les poids calculés en 3.3. Le VSM et WordNet utilisent le même index TF-IDF ; seule la représentation de la requête change. LSI utilise la même matrice documentaire, projetée dans l'espace latent.
""")

# =============================================================================
code(r"""
t0 = time.time()
runs = {"VSM": {}, "LSI": {}, "WordNet+VSM": {}}

for row in queries.itertuples():
    query_vector = vsm.query_vector(row.text)

    # VSM
    runs["VSM"][row.query_id] = vsm.doc_ids[vsm.search(query_vector)].tolist()

    # LSI (projection dans l'espace latent)
    runs["LSI"][row.query_id] = vsm.doc_ids[lsi.rank(query_vector, k_lsi)].tolist()

    # WordNet + VSM
    query_vector_qe = vsm.weighted_query_vector(qe_weights[row.query_id])
    runs["WordNet+VSM"][row.query_id] = vsm.doc_ids[vsm.search(query_vector_qe)].tolist()

print(f"Classements calculés en {time.time() - t0:.1f} s")

# Exemple concret : top 5 du VSM pour la requête 2
qid_example = 2
top5 = runs["VSM"][qid_example][:5]
example_table = pd.DataFrame({"rang": range(1, 6), "doc_id": top5})
example_table["pertinent"] = example_table["doc_id"].isin(qrels[qid_example])
example_table["titre"] = (
    docs.set_index("doc_id").loc[top5, "title"].str.slice(0, 85).values
)
display(Markdown(f"**Exemple — top 5 du VSM pour la requête {qid_example}**"))
display(example_table)
""")

# =============================================================================
md(r"""
### 5.2 Tableau comparatif global

Les colonnes sont, dans l'ordre : MAP, précision aux rangs 1/5/10/20/100, rappel à 100, F-mesure à 10 et à 100. Les écarts de MAP par rapport au VSM sont affichés sous le tableau et commentés dans la section 5.3.
""")

# =============================================================================
code(r"""
per_query = {}
summary = {}

for name, run in runs.items():
    per_query[name], summary[name] = evaluate(run, qrels)

results = pd.DataFrame(summary).T
columns_order = [
    "MAP",
    "P@1", "P@5", "P@10", "P@20", "P@100",
    "R@100",
    "F1@10", "F1@100",
]
results = results[columns_order]
results.index.name = "Méthode"

display(results.round(3))
results.to_csv(RESULT_DIR / "metriques_globales.csv", encoding="utf-8-sig")

print("\nÉcarts de MAP par rapport au VSM :")
display((results["MAP"] - results.loc["VSM", "MAP"]).to_frame("Δ MAP").round(4))
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Courbe P@k pour k = 1..100
# ---------------------------------------------------------------------------
max_k = 100
curves = {name: mean_precision_at_k(run, qrels, max_k) for name, run in runs.items()}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

for ax, upper_k, subtitle in [
    (axes[0], 100, "Vue globale (k = 1 à 100)"),
    (axes[1], 20, "Zoom sur les petits rangs (k = 1 à 20)"),
]:
    for name, curve in curves.items():
        ax.plot(
            np.arange(1, upper_k + 1),
            curve[:upper_k],
            label=name,
            color=COLORS[name],
            lw=2,
        )
    ax.axvline(10, color="grey", ls=":", lw=1)
    ax.set_xlabel("Seuil $k$")
    ax.set_ylabel("$P@k$ moyen (35 requêtes)")
    ax.set_title(subtitle)
    ax.set_xlim(1, upper_k)
    ax.set_ylim(0, 0.62)

axes[0].annotate("k = 10", xy=(10, 0.02), xytext=(13, 0.03), fontsize=8, color="grey")
axes[0].legend(fontsize=8)

fig.suptitle("Précision moyenne à $k$ en fonction de $k$", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "p_at_k.png", bbox_inches="tight")
plt.show()

selected_k = [1, 3, 5, 10, 20, 50, 100]
p_at_k_table = pd.DataFrame(
    {
        name: [curves[name][k - 1] for k in selected_k]
        for name in runs
    },
    index=[f"P@{k}" for k in selected_k],
).T
p_at_k_table.index.name = "Méthode"
display(p_at_k_table.round(3))
p_at_k_table.to_csv(RESULT_DIR / "p_at_k.csv", encoding="utf-8-sig")
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Comparaison visuelle des métriques principales
# ---------------------------------------------------------------------------
metrics = ["MAP", "R@100", "P@10", "F1@10"]
x = np.arange(len(metrics))
width = 0.26

fig, ax = plt.subplots(figsize=(8.5, 4.5))
for offset, name in zip((-width, 0, width), runs):
    values = results.loc[name, metrics].astype(float).values
    bars = ax.bar(
        x + offset,
        values,
        width,
        label=name,
        color=COLORS[name],
        edgecolor="white",
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

ax.set_xticks(x, metrics)
ax.set_ylabel("Score moyen")
ax.set_title("Comparaison des métriques principales")
ax.set_ylim(0, 0.82)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "metriques_globales.png", bbox_inches="tight")
plt.show()
""")

# =============================================================================
code(r"""
# ---------------------------------------------------------------------------
# Distribution des AP par requête
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4.3))
box = ax.boxplot(
    [per_query[name]["AP"].values for name in runs],
    patch_artist=True,
    widths=0.55,
    medianprops=dict(color="black", lw=1.5),
)
for patch, name in zip(box["boxes"], runs):
    patch.set_facecolor(COLORS[name])
    patch.set_alpha(0.65)

means = [per_query[name]["AP"].mean() for name in runs]
ax.scatter(range(1, len(runs) + 1), means, color="black", marker="D", zorder=5)
for position, mean in enumerate(means, start=1):
    ax.annotate(
        f"{mean:.3f}",
        (position, mean),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        fontweight="bold",
    )
ax.set_xticks(range(1, len(runs) + 1), list(runs))
ax.set_ylabel("Average Precision (AP)")
ax.set_title("Distribution de l'AP par requête (◆ = moyenne)")
fig.tight_layout()
fig.savefig(FIG_DIR / "ap_par_requete.png", bbox_inches="tight")
plt.show()

ap_stats = pd.DataFrame(
    {name: per_query[name]["AP"].describe() for name in runs}
).T[["mean", "std", "min", "50%", "max"]]
ap_stats.index.name = "Méthode"
display(ap_stats.round(3))

per_query_df = pd.concat(per_query, names=["méthode", "query_id"])
per_query_df.to_csv(RESULT_DIR / "metriques_par_requete.csv", encoding="utf-8-sig")
""")

# =============================================================================
md(r"""
### 5.3 Test de signification

Le test de Wilcoxon compare les AP appariées par requête. Une p-value supérieure à 0,05 signifie que l'écart observé n'est pas statistiquement significatif au seuil retenu.
""")

# =============================================================================
code(r"""
tests = []
for method_a, method_b in [
    ("VSM", "LSI"),
    ("VSM", "WordNet+VSM"),
    ("LSI", "WordNet+VSM"),
]:
    statistic, p_value = wilcoxon(
        per_query[method_a]["AP"],
        per_query[method_b]["AP"],
    )
    tests.append(
        {
            "Comparaison": f"{method_a} vs {method_b}",
            "Statistique W": statistic,
            "p-value": p_value,
            "Significatif (5 %)": "oui" if p_value < 0.05 else "non",
        }
    )

tests_df = pd.DataFrame(tests)
display(tests_df.round(4))
tests_df.to_csv(RESULT_DIR / "tests_wilcoxon.csv", index=False, encoding="utf-8-sig")
""")

# =============================================================================
md(r"""
**Lecture.** Les écarts de MAP entre VSM, LSI (à $k$ élevé) et WordNet+VSM sont faibles et **non significatifs** (p ≈ 0,12 et p ≈ 0,61). Autrement dit, sur cette collection et avec 35 requêtes, aucune de ces deux variantes ne domine clairement le VSM.

Le détail par requête montre cependant des comportements différents :

- LSI améliore l'AP sur **20 requêtes** et la dégrade sur **13** (2 ex æquo), avec un gain médian de +0,004 ;
- WordNet améliore **14 requêtes**, en laisse **6** inchangées et en dégrade **15** ; le gain moyen est presque entièrement porté par la requête 2 (+0,208 d'AP). Sans cette requête, le gain devient négligeable.
""")

# =============================================================================
md(r"""
### 5.4 Sensibilité de LSI au nombre de dimensions

Le choix de $k$ est crucial. On évalue ici LSI pour $k \in \{50, 100, 200, 300, 500, 800, 1000, 1200\}$, en utilisant toujours la même SVD de 1200 composantes (on tronque puis on renormalise). La plage 100–300 est celle qui est généralement citée dans les cours ; on vérifie si elle est adaptée à LISA.
""")

# =============================================================================
code(r"""
ks_sensitivity = [50, 100, 200, 300, 500, 800, 1000, 1200]
query_vectors = {
    qid: vsm.query_vector(text)
    for qid, text in zip(queries["query_id"], queries["text"])
}

sensitivity_rows = []
for k in ks_sensitivity:
    run_k = {
        qid: vsm.doc_ids[lsi.rank(query_vector, k)].tolist()
        for qid, query_vector in query_vectors.items()
    }
    _, summary_k = evaluate(run_k, qrels)
    sensitivity_rows.append(
        {
            "k": k,
            "Variance expliquée": variance[k - 1],
            "MAP": summary_k["MAP"],
            "P@10": summary_k["P@10"],
            "R@100": summary_k["R@100"],
        }
    )

sensitivity = pd.DataFrame(sensitivity_rows).set_index("k")
display(sensitivity.round(3))
sensitivity.to_csv(RESULT_DIR / "lsi_sensibilite.csv", encoding="utf-8-sig")

# Test : LSI à k=300 (valeur classique) vs VSM
run_lsi300 = {
    qid: vsm.doc_ids[lsi.rank(query_vector, 300)].tolist()
    for qid, query_vector in query_vectors.items()
}
per_query_lsi300, summary_lsi300 = evaluate(run_lsi300, qrels)
statistic, p_value = wilcoxon(per_query["VSM"]["AP"], per_query_lsi300["AP"])
print(
    f"LSI k=300 : MAP = {summary_lsi300['MAP']:.3f}, "
    f"P@10 = {summary_lsi300['P@10']:.3f} — "
    f"Wilcoxon vs VSM : p = {p_value:.4f}"
)
""")

# =============================================================================
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

ax = axes[0]
ax.plot(sensitivity.index, sensitivity["MAP"], marker="o", color=COLORS["VSM"], label="MAP")
ax.plot(sensitivity.index, sensitivity["P@10"], marker="s", color=COLORS["LSI"], label="P@10")
ax.axvline(k_lsi, color="crimson", ls=":", lw=1)
ax.axvline(300, color="grey", ls="--", lw=1)
ax.annotate("k = 300\n(plage classique)", xy=(300, 0.02), xytext=(320, 0.05), fontsize=8, color="grey")
ax.annotate(
    f"k = {k_lsi}\n(80 % var.)",
    xy=(k_lsi, 0.338),
    xytext=(430, 0.355),
    fontsize=8,
    color="crimson",
    arrowprops=dict(arrowstyle="->", color="crimson", lw=1),
)
ax.set_xscale("log")
ax.set_xlabel("Nombre de dimensions $k$ (échelle log)")
ax.set_ylabel("Score")
ax.set_title("Qualité de LSI en fonction de $k$")
ax.set_ylim(0, 0.40)
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(np.arange(1, len(variance) + 1), variance * 100, color="#333333", lw=1.6)
ax.axhline(80, color="crimson", ls="--", lw=1)
ax.axvline(k_lsi, color="crimson", ls=":", lw=1)
ax.set_xlabel("Nombre de dimensions $k$")
ax.set_ylabel("Variance expliquée cumulée (%)")
ax.set_title("Variance expliquée")
ax.set_ylim(0, 100)

fig.tight_layout()
fig.savefig(FIG_DIR / "lsi_sensibilite.png", bbox_inches="tight")
plt.show()
""")

# =============================================================================
md(r"""
### 5.5 Analyse de l'extension WordNet

Pour comprendre l'effet de l'extension, on compare les AP par requête. Le tableau ci-dessous montre les cinq plus gros gains et les cinq plus grosses pertes.
""")

# =============================================================================
code(r"""
delta_ap = per_query["WordNet+VSM"]["AP"] - per_query["VSM"]["AP"]
query_text = queries.set_index("query_id")["text"].str.slice(0, 105) + "…"

qe_analysis = pd.DataFrame(
    {
        "AP VSM": per_query["VSM"]["AP"],
        "AP WordNet+VSM": per_query["WordNet+VSM"]["AP"],
        "Δ AP": delta_ap,
        "Requête (début)": query_text,
    }
)

print("Cinq plus gros gains :")
display(qe_analysis.sort_values("Δ AP", ascending=False).head(5).round(3))

print("Cinq plus grosses pertes :")
display(qe_analysis.sort_values("Δ AP").head(5).round(3))

print(
    f"Requêtes améliorées : {(delta_ap > 1e-9).sum()} | "
    f"inchangées : {(delta_ap.abs() <= 1e-9).sum()} | "
    f"dégradées : {(delta_ap < -1e-9).sum()}"
)
print(f"Δ AP moyen : {delta_ap.mean():+.4f}")
print(f"Δ AP moyen sans la requête 2 : {delta_ap.drop(2).mean():+.4f}")

qe_analysis.to_csv(RESULT_DIR / "analyse_wordnet.csv", encoding="utf-8-sig")
""")

# =============================================================================
code(r"""
# Visualisation des écarts d'AP : l'effet de l'extension est très hétérogène.
fig, ax = plt.subplots(figsize=(9.5, 4.2))
bar_colors = [
    "#2ca02c" if value > 0 else "#d62728" if value < 0 else "#999999"
    for value in delta_ap.values
]
ax.bar(delta_ap.index, delta_ap.values, color=bar_colors)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Identifiant de requête")
ax.set_ylabel("Δ AP (WordNet − VSM)")
ax.set_title("Effet de l'extension WordNet, requête par requête")
ax.set_xticks(delta_ap.index)
fig.tight_layout()
fig.savefig(FIG_DIR / "wordnet_delta_ap.png", bbox_inches="tight")
plt.show()
""")

# =============================================================================
md(r"""
## 6. Discussion

### 6.1 Synthèse des résultats

| Méthode | MAP | P@10 | R@100 | F1@10 | Lecture |
|---|---:|---:|---:|---:|---|
| **VSM** | **0,331** | **0,263** | **0,725** | **0,251** | Référence robuste, précision à 10 maximale (à égalité avec WordNet) |
| LSI ($k \approx 1\,168$) | **0,338** | 0,254 | 0,725 | 0,242 | Gain de MAP très faible, meilleur P@1 (0,571), non significatif |
| WordNet + VSM | **0,337** | **0,263** | 0,722 | **0,251** | Gain de MAP porté par une seule requête, non significatif |
| *LSI ($k=300$, plage classique)* | *0,217* | *0,191* | *0,647* | *0,172* | *Nettement et significativement moins bon (p ≈ 0,03)* |

Les trois configurations principales sont **très proches**. Les écarts de MAP (moins de 0,01) sont inférieurs à la variabilité entre requêtes : le test de Wilcoxon ne rejette pas l'hypothèse d'égalité. En revanche, le choix de $k$ pour LSI a un effet massif et significatif.

### 6.2 Pourquoi le VSM est-il si difficile à battre ici ?

- Les documents sont **courts** (titre + résumé, environ 52 termes après prétraitement, 83 mots bruts) et le vocabulaire est spécialisé : l'appariement exact de termes est déjà très informatif.
- Les requêtes sont **longues** (environ 55 mots) : elles contiennent beaucoup de termes de contenu, ce qui donne au VSM un signal riche sans avoir besoin d'extension.
- La collection est **petite et homogène** : les thèmes se recouvrent, et une réduction de dimension agressive mélange des documents qui restent distinguables par leurs termes exacts.

### 6.3 LSI : un gain marginal, dépendant de $k$

Avec $k \approx 1\,168$ (80 % de variance), LSI améliore la MAP de +0,007 et le P@1 de +0,029, mais **baisse le P@10 de 0,009**. Il améliore 20 requêtes sur 35 (gain médian +0,004) et en dégrade 13. Les gains les plus nets concernent des requêtes où le vocabulaire varie (par exemple les requêtes 20, 23 et 24, avec +0,09 à +0,10 d'AP) ; les pertes les plus fortes concernent des requêtes dont les termes rares sont importants (requêtes 12 et 1, avec −0,17 et −0,12).

La courbe de sensibilité est le résultat le plus instructif : à $k=100$ ou $300$, LSI est très loin du VSM (MAP 0,15 et 0,22). Il faut environ **800 dimensions** pour rejoindre le VSM. Autrement dit, sur cette collection, le « vrai » gain sémantique de LSI est faible ; l'essentiel de l'information utile est déjà porté par les termes, et la réduction de dimension ne fait que compenser une perte d'information. Cela ne condamne pas LSI — sur de plus grandes collections, avec plus de documents par thème, la réduction peut être bénéfique — mais montre que **le choix de $k$ doit être validé empiriquement**, pas fixé à 100 par convention.

### 6.4 WordNet : une extension à double tranchant

L'extension apporte un gain moyen de +0,006 de MAP, mais ce gain est presque entièrement dû à la **requête 2** (+0,208 d'AP). Cette requête porte sur les « non-usagers des bibliothèques » : WordNet propose `survey` pour `studies`, `document` pour `papers`, etc., ce qui aide réellement à retrouver les documents pertinents. Ailleurs, les gains et pertes sont minuscules : 15 requêtes sont légèrement dégradées, 14 légèrement améliorées, 6 inchangées. Sans la requête 2, le gain moyen devient pratiquement nul (+0,0005).

Les exemples de la section 3.3 illustrent la cause principale : **le premier sens de WordNet est souvent le mauvais dans ce domaine**. `store` (mémoire) est associé à « magasin » et `architecture` (machine) à « ouvrage d'architecture » — deux ajouts heureusement écartés par le filtre de fréquence — tandis que `charging` (facturation) est rattaché au sens « attaquer » (`bear`), `novel` (nouveau) à `fresh` et `also` à `besides`. L'extension introduit alors des termes hors sujet et peut faire dériver la requête. Une désambiguïsation (Lesk, signatures contextuelles) ou un thésaurus spécialisé serait nécessaire pour exploiter WordNet plus finement ; des essais exploratoires avec Lesk n'ont pas amélioré la MAP, ce qui confirme la difficulté.

### 6.5 Ce que les mesures racontent

Les mesures ne classent pas les méthodes de la même façon :

- **P@1** favorise LSI (0,571 contre 0,543) : la projection latente rapproche parfois le bon document très tôt.
- **P@10** place le VSM et WordNet à égalité (0,263), devant LSI (0,254) : LSI « décroche » plus vite au-delà des premiers rangs.
- **MAP** favorise légèrement LSI, mais l'écart n'est pas significatif.
- **R@100** est quasi identique pour VSM et LSI (0,725), et légèrement inférieur pour WordNet (0,722).

Il est donc essentiel de ne pas conclure sur une seule mesure. Pour un moteur réel, le choix dépendrait du coût des faux positifs (précision) et des documents manqués (rappel), ainsi que du budget de calcul : LSI nécessite une SVD de grande dimension, alors que le VSM tient dans une multiplication matricielle creuse.

### 6.6 Limites et menaces de validité

1. **Taille de l'évaluation** : 35 requêtes seulement. Les tests statistiques ont une puissance limitée et les moyennes sont sensibles aux cas extrêmes (requête 2 pour WordNet).
2. **Jugements incomplets** : le README estime à 80 % la couverture des documents pertinents. Le rappel est donc sous-estimé, et des différences entre systèmes peuvent être dues à des documents non jugés.
3. **Pertinence binaire** : on ignore les degrés de pertinence ; une évaluation graduée (nDCG) pourrait nuancer les résultats.
4. **Pas de jeu de développement** : les hyperparamètres de WordNet ($\alpha$, nombre de termes) ont été fixés après quelques essais exploratoires ; ils ne sont pas optimisés par requête, mais ils ne sont pas non plus issus d'un jeu de validation séparé. Le seuil de variance pour LSI (80 %) est, lui, indépendant des qrels.
5. **Prétraitement anglais standard** : Porter et les stopwords NLTK ne sont pas adaptés au domaine ; une lemmatisation ou un lexique spécialisé pourrait changer les résultats.
6. **Comparaison interne uniquement** : les valeurs absolues ne sont pas comparables à celles de Cranfield ou d'autres collections, car la difficulté, la taille et les jugements diffèrent.

### 6.7 Pistes d'amélioration

- **Feedback de pertinence** : Rocchio ou RM3/Bo1 pour une extension de requête guidée par les documents, souvent plus fiable que WordNet seul.
- **Désambiguïsation** : Lesk, Word Sense Disambiguation supervisée, ou plongements contextuels pour choisir le bon sens avant d'étendre.
- **Représentations denses** : BM25 reste une référence solide ; Sentence-BERT ou un cross-encoder pourraient mieux capturer la synonymie.
- **Segmentation des requêtes** : LISA contient une partie narrative et une liste de mots-clés ; utiliser uniquement les mots-clés, ou pondérer les deux parties, pourrait améliorer la précision.
- **LSI avec pondération log-entropie** : la pondération classique de LSI diffère du TF-IDF ; un prétraitement adapté pourrait stabiliser les résultats à faible $k$.
- **Évaluation plus riche** : nDCG, bpref (adapté aux jugements incomplets), intervalles de confiance bootstrap.

## 7. Conclusion

Sur la collection LISA, le **modèle vectoriel TF-IDF** reste la référence la plus solide : précision à 10 maximale (à égalité avec WordNet), rappel à 100 équivalent à LSI, et surtout une simplicité et un coût de calcul sans équivalent. **LSI** n'apporte qu'un gain marginal de MAP, non significatif, et devient très mauvais si l'on choisit une dimension trop faible (100–300) ; il faut environ 800 dimensions pour rattraper le VSM. **WordNet+VSM** apporte lui aussi un gain marginal, concentré sur une requête, et souffre du décalage entre les sens généraux de WordNet et le vocabulaire spécialisé de la bibliothéconomie.

Le projet illustre trois points méthodologiques importants en recherche d'information :

1. **le choix des paramètres** (ici $k$ pour LSI, $\alpha$ pour WordNet) peut avoir plus d'effet que le choix du modèle ;
2. **une seule mesure ne suffit pas** : P@1, P@10 et MAP peuvent désigner des gagnants différents ;
3. **l'évaluation est dépendante du benchmark** : les conclusions obtenues sur LISA ne se transposent pas nécessairement à Cranfield ou à une collection web à grande échelle.

## 8. Reproductibilité

### 8.1 Fichiers du projet

```
ir-mini-projet/
├── mini_projet_RI_LISA.ipynb      # ce notebook (exécuté)
├── rapport_mini_projet.html       # export HTML lisible
├── README.md                      # résumé et instructions
├── requirements.txt               # dépendances Python
├── data/                          # collection LISA brute
│   ├── LISA.QUE
│   ├── LISARJ.NUM
│   └── LISA0.001 ... LISA5.850
├── figures/                       # figures générées
└── resultats/                     # tableaux CSV générés
```

### 8.2 Installation et exécution

```powershell
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace mini_projet_RI_LISA.ipynb
python -m jupyter nbconvert --to html mini_projet_RI_LISA.ipynb --output rapport_mini_projet.html
```

Les ressources NLTK (`wordnet`, `stopwords`, `punkt`, tagger) sont téléchargées automatiquement par le notebook. La collection est déjà présente dans `data/` ; sinon, le notebook la télécharge depuis Glasgow.

**Temps d'exécution observé :** environ 1 à 2 minutes sur un ordinateur portable récent, dont l'essentiel pour la SVD de 1 200 composantes.

### 8.3 Correspondance avec le sujet

| Exigence | Réalisation |
|---|---|
| Benchmark autre que Cranfield | LISA, section 1 |
| Modèle vectoriel (VSM) | Section 3.1, résultats 5.2 |
| LSI | Section 3.2, résultats 5.2 et sensibilité 5.4 |
| WordNet + VSM | Section 3.3, résultats 5.2 et analyse 5.5 |
| Rappel, précision, F-mesure | Section 4.2, tableau 5.2 |
| P@k en faisant varier $k$ | Section 5.2, courbe et tableau |
| MAP | Sections 4.2 et 5.2 |
""")

# =============================================================================
code(r"""
# Liste des livrables générés
print("Figures :")
for path in sorted(FIG_DIR.glob("*.png")):
    print(f"  - {path.name} ({path.stat().st_size / 1024:.0f} Ko)")

print("\nRésultats :")
for path in sorted(RESULT_DIR.glob("*.csv")):
    print(f"  - {path.name} ({path.stat().st_size / 1024:.0f} Ko)")
""")

# =============================================================================
# Les sources des cellules sont des raw strings : on corrige les triples
# guillemets qui ont dû être échappés pour ne pas terminer la chaîne du builder.
for cell in cells:
    if cell.cell_type == "code":
        cell.source = cell.source.replace('\\"\\"\\"', '"""')

nb = new_notebook(cells=cells)
nb.metadata.update(
    {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
        "title": "Mini-projet IR — LISA : VSM, LSI, WordNet+VSM",
        "authors": [{"name": "À compléter"}],
    }
)
nbformat.write(nb, OUT)
print("Notebook écrit :", OUT)
print("Nombre de cellules :", len(nb.cells))
