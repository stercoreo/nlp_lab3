import json
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import spacy
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA

from settings import (
    EN_TEXT_FILE, UK_TEXT_FILE, OUT_TASK1,
    W2V_VECTOR_SIZE, W2V_WINDOW, W2V_MIN_COUNT, W2V_EPOCHS,
)


nlp_en = spacy.load("en_core_web_sm")
nlp_uk = spacy.load("uk_core_news_sm")



def load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def sent_split(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]


def tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[A-Za-zА-Яа-яЄєІіЇїҐґ]{2,}", text.lower())


def doc_vector_w2v(model: Word2Vec, tokens: list[str]) -> np.ndarray:
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(model.vector_size)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def save_json(obj, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)



def run_tfidf(text: str, lang: str, out_dir: str) -> dict:
    sents = sent_split(text)
    mid = len(sents) // 2
    half1 = " ".join(sents[:mid])
    half2 = " ".join(sents[mid:])
    phrase = sents[0] if sents else text[:100]

    docs = [text, half1, half2, phrase]
    labels = ["full", "half1", "half2", "phrase"]

    vec = TfidfVectorizer(max_features=200)
    matrix = vec.fit_transform(docs).toarray()

    top_terms = sorted(zip(vec.get_feature_names_out(), matrix[0]),
                       key=lambda x: -x[1])[:10]

    sims = {
        "half1_vs_half2":  float(cosine_similarity([matrix[1]], [matrix[2]])[0][0]),
        "full_vs_full":    float(cosine_similarity([matrix[0]], [matrix[0]])[0][0]),
        "phrase_vs_full":  float(cosine_similarity([matrix[3]], [matrix[0]])[0][0]),
    }

    result = {"top_terms": [{"term": t, "score": round(s, 4)} for t, s in top_terms],
              "similarities": {k: round(v, 4) for k, v in sims.items()}}

    save_json(result, os.path.join(out_dir, f"tfidf_{lang}.json"))
    print(f"  TF-IDF [{lang}] — half1 vs half2: {sims['half1_vs_half2']:.4f} | "
          f"phrase vs full: {sims['phrase_vs_full']:.4f}")
    return result



def run_w2v(text: str, lang: str, out_dir: str) -> dict:
    sents_raw = sent_split(text)
    corpus = [tokenize_simple(s) for s in sents_raw]
    mid = len(corpus) // 2

    model = Word2Vec(sentences=corpus, vector_size=W2V_VECTOR_SIZE,
                     window=W2V_WINDOW, min_count=W2V_MIN_COUNT, epochs=W2V_EPOCHS, seed=42)

    all_tokens = tokenize_simple(text)
    v_full  = doc_vector_w2v(model, all_tokens)
    v_half1 = doc_vector_w2v(model, tokenize_simple(" ".join(sents_raw[:mid])))
    v_half2 = doc_vector_w2v(model, tokenize_simple(" ".join(sents_raw[mid:])))
    v_phrase = doc_vector_w2v(model, tokenize_simple(sents_raw[0]))
    v_random = np.random.default_rng(0).standard_normal(W2V_VECTOR_SIZE)

    sims = {
        "half1_vs_half2":  round(cosine(v_half1, v_half2), 4),
        "full_vs_full":    round(cosine(v_full, v_full), 4),
        "phrase_vs_full":  round(cosine(v_phrase, v_full), 4),
        "random_vs_full":  round(cosine(v_random, v_full), 4),
    }

    vocab_words = list(model.wv.key_to_index.keys())[:30]
    vecs = np.array([model.wv[w] for w in vocab_words])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vecs)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(coords[:, 0], coords[:, 1], alpha=0.6)
    for i, w in enumerate(vocab_words):
        ax.annotate(w, (coords[i, 0], coords[i, 1]), fontsize=8)
    ax.set_title(f"Word2Vec PCA — {lang.upper()}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"w2v_pca_{lang}.png"), dpi=150)
    plt.close()

    result = {"similarities": sims}
    save_json(result, os.path.join(out_dir, f"w2v_{lang}.json"))
    print(f"  Word2Vec [{lang}] — half1 vs half2: {sims['half1_vs_half2']:.4f} | "
          f"phrase vs full: {sims['phrase_vs_full']:.4f}")
    return result



def run_pos(text: str, lang: str, out_dir: str, nlp) -> dict:
    doc = nlp(text[:10000])

    tags = [(token.text, token.pos_, token.tag_) for token in doc
            if not token.is_space and not token.is_punct]
    tag_freq = Counter(token.pos_ for token in doc
                       if not token.is_space and not token.is_punct)

    labels = list(tag_freq.keys())
    counts = list(tag_freq.values())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, counts, color="#4C72B0")
    ax.set_title(f"POS-теги — {lang.upper()}")
    ax.set_xlabel("POS")
    ax.set_ylabel("Кількість")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"pos_{lang}.png"), dpi=150)
    plt.close()

    result = {
        "tag_frequency": dict(tag_freq.most_common()),
        "sample_tags": [{"text": t, "pos": p, "tag": g} for t, p, g in tags[:30]],
    }
    save_json(result, os.path.join(out_dir, f"pos_{lang}.json"))
    print(f"  POS [{lang}] — топ теги: {dict(tag_freq.most_common(5))}")
    return result



def run_comparison(tfidf_en, tfidf_uk, w2v_en, w2v_uk, out_dir: str) -> None:
    summary = {
        "tfidf": {
            "EN": tfidf_en["similarities"],
            "UK": tfidf_uk["similarities"],
        },
        "w2v": {
            "EN": w2v_en["similarities"],
            "UK": w2v_uk["similarities"],
        },
        "recommendations": {
            "topic_detection": (
                "TF-IDF ефективний для визначення тематики через ключові терміни. "
                "Word2Vec краще вловлює семантичну близькість між документами схожої теми."
            ),
            "sentiment_analysis": (
                "Word2Vec перевершує TF-IDF у визначенні тональності, "
                "оскільки враховує контекст слова. "
                "POS-фільтрація (ADJ+ADV) підсилює тональний сигнал."
            ),
            "other_applications": (
                "Векторне уявлення застосовується в: рекомендаційних системах, "
                "семантичному пошуку, кластеризації документів, "
                "виявленні плагіату та машинному перекладі."
            ),
        },
    }
    save_json(summary, os.path.join(out_dir, "comparison_summary.json"))


    methods = ["TF-IDF EN", "TF-IDF UK", "W2V EN", "W2V UK"]
    half_sims = [
        tfidf_en["similarities"]["half1_vs_half2"],
        tfidf_uk["similarities"]["half1_vs_half2"],
        w2v_en["similarities"]["half1_vs_half2"],
        w2v_uk["similarities"]["half1_vs_half2"],
    ]
    phrase_sims = [
        tfidf_en["similarities"]["phrase_vs_full"],
        tfidf_uk["similarities"]["phrase_vs_full"],
        w2v_en["similarities"]["phrase_vs_full"],
        w2v_uk["similarities"]["phrase_vs_full"],
    ]

    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.2, half_sims,   0.4, label="Half1 vs Half2", color="#4C72B0")
    ax.bar(x + 0.2, phrase_sims, 0.4, label="Phrase vs Full",  color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("Порівняння методів векторизації")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comparison_plot.png"), dpi=150)
    plt.close()
    print(f"  [OK] comparison_summary.json + comparison_plot.png")



def main() -> None:
    os.makedirs(OUT_TASK1, exist_ok=True)
    print("=" * 60)
    print("task1.py — Векторизація та POS-тегування")
    print("=" * 60)

    print("\nЗавантаження текстів...")
    text_en = load_text(EN_TEXT_FILE)
    text_uk = load_text(UK_TEXT_FILE)
    print(f"  EN: {len(text_en)} символів | UK: {len(text_uk)} символів")

    print("\n[1] TF-IDF векторизація...")
    tfidf_en = run_tfidf(text_en, "en", OUT_TASK1)
    tfidf_uk = run_tfidf(text_uk, "uk", OUT_TASK1)

    print("\n[2] Word2Vec векторизація...")
    w2v_en = run_w2v(text_en, "en", OUT_TASK1)
    w2v_uk = run_w2v(text_uk, "uk", OUT_TASK1)

    print("\n[3] POS-тегування (spaCy)...")
    pos_en = run_pos(text_en, "en", OUT_TASK1, nlp_en)
    pos_uk = run_pos(text_uk, "uk", OUT_TASK1, nlp_uk)

    print("\n[4] Порівняльний аналіз...")
    run_comparison(tfidf_en, tfidf_uk, w2v_en, w2v_uk, OUT_TASK1)

    print(f"\n[Готово] Результати збережено у {OUT_TASK1}/")


if __name__ == "__main__":
    main()
