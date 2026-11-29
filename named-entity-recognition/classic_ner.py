# classic_ner.py · Copyright (c) 2026 Alireza Bayat Makou · SPDX-License-Identifier: MIT
# License text: https://github.com/alirezabayatmk/language-modeling/blob/main/LICENSE-CODE · Simulation: https://alirezabayatmk.github.io/language-modeling/named-entity-recognition/
"""Named entity recognition without neural networks, in one file: hand-written rules, a gazetteer, an HMM with Viterbi,
a token classifier (logistic regression) and a CRF.

CoNLL-2003 English (Reuters news, 1996): build each method on the training set, score it on the test set at the entity
level. Runs on a CPU in about 2 minutes (the token classifier trains for about 1 minute, the CRF for about 10 seconds).
"""
import re
from collections import Counter, defaultdict

import numpy as np
import sklearn_crfsuite
from datasets import load_dataset
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
K, START = len(TAGS), len(TAGS)                      # 9 tags; row 9 of the transition table is the sentence start
IDX = {t: i for i, t in enumerate(TAGS)}

# ================================================================ 1. Data (one (words, tags) pair per sentence)
ds = load_dataset("lhoestq/conll2003")
train = [(r["tokens"], [TAGS[t] for t in r["ner_tags"]]) for r in ds["train"]]
test = [(r["tokens"], [TAGS[t] for t in r["ner_tags"]]) for r in ds["test"]]


# ================================================================ 2. Scoring (entities, not tokens)
def bio_to_spans(tags):
    spans, start, typ = [], None, None
    for i, t in enumerate(tags + ["O"]):
        if t == "O" or t.startswith("B-") or t[2:] != typ:      # the open entity ends here
            if typ is not None:
                spans.append((start, i, typ))
            start, typ = (i, t[2:]) if t != "O" else (None, None)
    return spans


def spans_to_bio(spans, n):
    tags = ["O"] * n
    for s, e, typ in spans:
        tags[s:e] = ["B-" + typ] + ["I-" + typ] * (e - s - 1)
    return tags


def entity_prf(gold_tags, pred_tags):
    tp = fp = fn = 0
    for g, p in zip(gold_tags, pred_tags):
        G, P = set(bio_to_spans(g)), set(bio_to_spans(p))
        tp, fp, fn = tp + len(G & P), fp + len(P - G), fn + len(G - P)
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-12)


# ================================================================ 3. Rules (written by hand, after reading the training set)
STOP = set("The A An He She It In On At But And Or If As For To Of By With From This That These Those There They We I "
           "You His Her Its Their Our When While After Before Some One Two Three All No Not So Then Also What Who "
           "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March April May June July "
           "August September October November December".split())
TITLES = set("Mr Mr. Mrs Mrs. Ms Dr Dr. President Minister Prime Chancellor King Queen Pope Sir Senator Governor".split())
ORG_WORDS = set("Inc Inc. Corp Corp. Ltd Co Co. Group Party Union Commission Ministry Bank Council Association "
                "University Club Airlines Agency Committee Federation Corporation Institute Exchange Board Court".split())
DATE = re.compile(r"\d{4}-\d\d-\d\d")


def candidates(words):                               # runs of capitalized words, without STOP words and titles
    spans, i = [], 0
    while i < len(words):
        j = i
        while j < len(words) and words[j][0].isupper() and words[j] not in STOP | TITLES:
            j += 1
        if j > i:
            spans.append((i, j))
        i = max(j, i + 1)
    return spans


RULES = [  # (name, test on words[s:e] in its sentence, type); the first rule that fires decides
    ("a title before it", lambda w, s, e: s > 0 and w[s - 1] in TITLES, "PER"),
    ("ends in an organization word", lambda w, s, e: w[e - 1] in ORG_WORDS, "ORG"),
    ("one word before a date (dateline)", lambda w, s, e: e - s == 1 and e < len(w) and DATE.fullmatch(w[e]), "LOC"),
    ("a nationality ending", lambda w, s, e: e - s == 1 and re.fullmatch(r"[A-Z][a-z]+(an|ish|ese|i)", w[s]), "MISC"),
    ("an acronym", lambda w, s, e: e - s == 1 and re.fullmatch(r"[A-Z]{2,5}|([A-Z]\.){2,3}", w[s]), "ORG"),
    ("in brackets (sports results)", lambda w, s, e: 0 < s and e < len(w) and w[s - 1] == "(" and w[e] == ")", "LOC"),
    ("after in, at, from, to, near", lambda w, s, e: s > 0 and w[s - 1] in {"in", "at", "from", "to", "near"}, "LOC"),
    ("two or three words", lambda w, s, e: 2 <= e - s <= 3, "PER"),
    ("anything else", lambda w, s, e: True, "ORG"),   # ORG: the best default on the training set
]


def rule_spans(words):                               # [(start, end, type, rule)]
    if len(words) > 3 and all(w.isupper() or not w.isalpha() for w in words):
        return []                                    # a headline in capitals: capitals say nothing
    spans = []
    for s, e in candidates(words):
        for name, fires, typ in RULES:               # the first rule that fires decides the type
            if fires(words, s, e):
                spans.append((s, e, typ, name))
                break
    return spans


def rules_tag(words):
    return spans_to_bio([sp[:3] for sp in rule_spans(words)], len(words))


# ================================================================ 4. Gazetteer (a list of names)
type_counts = defaultdict(Counter)
for words, tags in train:
    for s, e, typ in bio_to_spans(tags):
        type_counts[" ".join(words[s:e])][typ] += 1
GAZETTEER = {name: c.most_common(1)[0][0] for name, c in type_counts.items()}
MAX_LEN = max(len(name.split()) for name in GAZETTEER)


def gazetteer_tag(words):
    tags, i = ["O"] * len(words), 0
    while i < len(words):
        for L in range(min(MAX_LEN, len(words) - i), 0, -1):    # the longest name first
            name = " ".join(words[i:i + L])
            if name in GAZETTEER:
                typ = GAZETTEER[name]
                tags[i:i + L] = ["B-" + typ] + ["I-" + typ] * (L - 1)
                i += L
                break
        else:
            i += 1
    return tags


# ================================================================ 5. HMM (counts and Viterbi)
def unk_plain(w):
    return "<UNK>"


def unk_shape(w):
    if w.isalpha() and w.isupper():
        return "<UNK-ALLCAPS>"
    if w[0].isupper():
        return "<UNK-Cap>"
    if any(c.isdigit() for c in w):
        return "<UNK-digit>"
    return "<UNK-lower>"


def train_hmm(data, unk, smooth=0.1):
    freq = Counter(w for words, _ in data for w in words)
    trans = np.full((K + 1, K), smooth)              # trans[i, j]: how often tag i is followed by tag j
    emit = defaultdict(lambda: np.zeros(K))          # emit[w][j]: how often tag j emits word w
    for words, tags in data:
        prev = START
        for w, t in zip(words, tags):
            trans[prev, IDX[t]] += 1
            w = w if freq[w] > 1 else unk(w)        # rare words stand for unknown words
            emit[w][IDX[t]] += 1
            prev = IDX[t]
    log_trans = np.log(trans / trans.sum(1, keepdims=True))                       # log P(z_t | z_{t-1})
    per_tag = sum(emit.values())
    log_emit = {w: np.log((c + 0.01) / (per_tag + 0.01 * len(emit))) for w, c in emit.items()}   # log P(w | z)
    return log_trans, log_emit


def emissions(words, log_emit, unk):
    fallback = np.full(K, -20.0)
    return np.stack([log_emit[w] if w in log_emit else log_emit.get(unk(w), fallback) for w in words])


def viterbi(em, log_trans):
    n = len(em)
    delta, back = np.zeros((n, K)), np.zeros((n, K), dtype=int)
    delta[0] = log_trans[START] + em[0]
    for t in range(1, n):
        scores = delta[t - 1][:, None] + log_trans[:K]     # scores[i, j]: best path to tag i, then i -> j
        back[t] = scores.argmax(0)
        delta[t] = scores.max(0) + em[t]
    path = [int(delta[-1].argmax())]
    for t in range(n - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return [TAGS[j] for j in reversed(path)], delta, back


# ================================================================ 6. Features (of a word in its sentence)
def word_shape(w):
    s = re.sub("[A-Z]", "X", re.sub("[a-z]", "x", re.sub("[0-9]", "d", w)))
    return re.sub(r"(.)\1+", r"\1\1", s)


def word_features(words, i):
    w = words[i]
    f = {"bias": 1.0, "word.lower": w.lower(), "shape": word_shape(w),
         "is_title": w.istitle(), "is_upper": w.isupper(), "suffix3": w[-3:], "suffix2": w[-2:]}
    if i > 0:
        f.update({"-1:word.lower": words[i - 1].lower(), "-1:is_title": words[i - 1].istitle()})
    else:
        f["BOS"] = True
    if i < len(words) - 1:
        f.update({"+1:word.lower": words[i + 1].lower(), "+1:is_title": words[i + 1].istitle()})
    else:
        f["EOS"] = True
    return f


def active(f):                                       # the features that are on: strings become name:value
    return {(f"{k}:{v}" if isinstance(v, str) else k): 1.0 for k, v in f.items() if isinstance(v, str) or v}


# ================================================================ 7. Token classifier (logistic regression, one word at a time)
def train_classifier(C=5.0):                         # C = 5: the same L2 penalty as the CRF's c2 = 0.1
    vec = DictVectorizer()
    X = vec.fit_transform([active(word_features(w, i)) for w, _ in train for i in range(len(w))])
    clf = LogisticRegression(C=C, max_iter=300).fit(X, [t for _, tags in train for t in tags])
    return vec, clf


def classifier_tag(vec, clf, words):
    return list(clf.predict(vec.transform([active(word_features(words, i)) for i in range(len(words))])))


# ================================================================ 8. CRF (the same features, plus tag-to-tag scores)
def train_crf(feature_fn, iterations=50):
    crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=iterations,
                               all_possible_transitions=True)
    crf.fit([[feature_fn(w, i) for i in range(len(w))] for w, _ in train], [t for _, t in train])
    return crf


def crf_tag(crf, words):
    return crf.predict_single([word_features(words, i) for i in range(len(words))])


# ================================================================ 9. Run (score every method)
if __name__ == "__main__":
    gold = [t for _, t in test]
    log_trans, log_emit = train_hmm(train, unk_shape)
    vec, clf = train_classifier()
    crf = train_crf(word_features)
    for name, tag in [("rules", rules_tag), ("gazetteer", gazetteer_tag),
                      ("HMM", lambda w: viterbi(emissions(w, log_emit, unk_shape), log_trans)[0]),
                      ("token classifier", lambda w: classifier_tag(vec, clf, w)),
                      ("CRF", lambda w: crf_tag(crf, w))]:
        p, r, f = entity_prf(gold, [tag(w) for w, _ in test])
        print(f"{name:17s} P {p:.3f}  R {r:.3f}  F1 {f:.3f}")
