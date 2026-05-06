import argparse
import json
import os
import re
from datetime import datetime

import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from settings import (
    FAQ_FILE, LOG_NEGATIVE, LOG_POSITIVE, LOG_QUESTIONS,
    OUT_TASK2, TOP_FAQ_N,
)


nlp = spacy.load("en_core_web_sm")

POSITIVE_WORDS = {
    "great", "good", "excellent", "amazing", "wonderful", "fantastic",
    "love", "perfect", "happy", "satisfied", "awesome", "best",
    "brilliant", "outstanding", "superb", "pleasant", "delighted",
    "helpful", "fast", "friendly", "recommend", "thank", "thanks",
}

NEGATIVE_WORDS = {
    "bad", "terrible", "awful", "horrible", "poor", "worst",
    "hate", "disappointed", "unhappy", "slow", "broken", "useless",
    "frustrated", "angry", "unacceptable", "disgraceful", "rude",
    "problem", "issue", "fail", "failed", "refund", "complaint",
    "wrong", "never", "waste", "scam", "ridiculous",
}

WH_WORDS = {"what", "when", "where", "who", "why", "how"}
AUX_STARTERS = {"is", "are", "can", "could", "do", "does", "will",
                 "would", "should", "have", "has", "did", "was", "were"}



def load_faq() -> tuple[list[str], list[str], TfidfVectorizer, np.ndarray]:
    with open(FAQ_FILE, encoding="utf-8") as f:
        faq = json.load(f)
    questions = [item["question"] for item in faq]
    answers   = [item["answer"]   for item in faq]
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(questions).toarray()
    return questions, answers, vec, matrix



def _load_log(path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return []


def _save_log(path: str, records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def log_entry(path: str, text: str, extra: dict | None = None) -> None:
    records = _load_log(path)
    entry = {"timestamp": datetime.now().isoformat(), "text": text}
    if extra:
        entry.update(extra)
    records.append(entry)
    _save_log(path, records)



def classify(text: str) -> str:
    """Визначити тип повідомлення: 'question' / 'positive' / 'negative' / 'neutral'."""
    doc = nlp(text.strip())
    tokens_lower = [t.text.lower() for t in doc if not t.is_punct and not t.is_space]

    has_question_mark = text.strip().endswith("?")
    first_word = tokens_lower[0] if tokens_lower else ""
    has_wh = any(t in WH_WORDS for t in tokens_lower[:4])
    has_aux_inversion = first_word in AUX_STARTERS

    if has_question_mark or has_wh or has_aux_inversion:
        return "question"

    pos_score = sum(1 for t in tokens_lower if t in POSITIVE_WORDS)
    neg_score = sum(1 for t in tokens_lower if t in NEGATIVE_WORDS)

    if neg_score > pos_score:
        return "negative"
    if pos_score > neg_score:
        return "positive"

    adj_adv = [t.text.lower() for t in doc if t.pos_ in ("ADJ", "ADV")]
    pos_adj = sum(1 for w in adj_adv if w in POSITIVE_WORDS)
    neg_adj = sum(1 for w in adj_adv if w in NEGATIVE_WORDS)
    if neg_adj > pos_adj:
        return "negative"
    if pos_adj > neg_adj:
        return "positive"

    return "neutral"


def find_faq_answer(text: str, faq_questions: list[str], faq_answers: list[str],
                    vec: TfidfVectorizer, faq_matrix: np.ndarray,
                    threshold: float = 0.25) -> str | None:
    """Знайти відповідь з FAQ якщо схожість > threshold."""
    try:
        q_vec = vec.transform([text]).toarray()
        sims = cosine_similarity(q_vec, faq_matrix)[0]
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= threshold:
            return faq_answers[best_idx]
    except Exception:
        pass
    return None



RESPONSE_POSITIVE = (
    "Thank you for your positive feedback! "
    "We are glad you had a great experience. Your opinion means a lot to us."
)

RESPONSE_NEGATIVE = (
    "We sincerely apologize for your experience. "
    "Your complaint has been received and will be processed immediately by our team. "
    "We will contact you as soon as possible to resolve the issue."
)

RESPONSE_NEUTRAL = (
    "Thank you for your message. "
    "If you have any questions or need assistance, please feel free to ask."
)

RESPONSE_QUESTION_DEFAULT = (
    "Thank you for your question! "
    "Our support team has logged it and will get back to you shortly."
)


def get_response(text: str, msg_type: str, faq_questions, faq_answers, vec, faq_matrix) -> str:
    if msg_type == "question":
        faq_ans = find_faq_answer(text, faq_questions, faq_answers, vec, faq_matrix)
        if faq_ans:
            return f"[FAQ] {faq_ans}"
        return RESPONSE_QUESTION_DEFAULT

    if msg_type == "positive":
        return RESPONSE_POSITIVE

    if msg_type == "negative":
        return RESPONSE_NEGATIVE

    return RESPONSE_NEUTRAL



def process_message(text: str, faq_questions, faq_answers, vec, faq_matrix,
                    verbose: bool = True) -> dict:
    msg_type = classify(text)
    response = get_response(text, msg_type, faq_questions, faq_answers, vec, faq_matrix)

    doc = nlp(text.strip())
    pos_tags = [(t.text, t.pos_) for t in doc if not t.is_punct and not t.is_space]

    log_path = {
        "positive": LOG_POSITIVE,
        "negative": LOG_NEGATIVE,
        "question": LOG_QUESTIONS,
        "neutral":  LOG_QUESTIONS,
    }[msg_type]

    log_entry(log_path, text, {"type": msg_type, "pos_tags": pos_tags[:10]})

    result = {"input": text, "type": msg_type,
              "response": response, "pos_tags": pos_tags}

    if verbose:
        print(f"\n  Input   : {text}")
        print(f"  Type    : {msg_type.upper()}")
        print(f"  POS     : {pos_tags[:6]}...")
        print(f"  Response: {response}")

    return result


def run_demo(faq_questions, faq_answers, vec, faq_matrix) -> list[dict]:
    """Демо-режим з набором тестових повідомлень."""
    test_messages = [
        "What are your working hours?",
        "How long does shipping take?",
        "Do you offer discounts for students?",
        "The product is absolutely amazing, I love it!",
        "Great service, very fast and friendly support team.",
        "The item arrived damaged and customer service was terrible.",
        "I am very disappointed with the quality of your product.",
        "My order has been delayed for two weeks, this is unacceptable.",
        "Thank you for the quick delivery.",
        "Can I return an item purchased last month?",
        "The packaging was perfect and everything arrived on time.",
        "Your website keeps crashing every time I try to checkout.",
    ]

    results = []
    print("\n" + "=" * 60)
    print("DEMO MODE — обробка тестових повідомлень")
    print("=" * 60)
    for msg in test_messages:
        r = process_message(msg, faq_questions, faq_answers, vec, faq_matrix)
        results.append(r)

    export = [{"input": r["input"], "type": r["type"],
               "response": r["response"],
               "pos_sample": r["pos_tags"][:5]} for r in results]
    path = os.path.join(OUT_TASK2, "demo_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(export, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] {path}")
    return results


def run_stats(out_dir: str) -> None:
    """Підрахувати статистику по логах."""
    stats = {}
    for label, path in [("positive", LOG_POSITIVE),
                         ("negative", LOG_NEGATIVE),
                         ("questions", LOG_QUESTIONS)]:
        records = _load_log(path)
        stats[label] = len(records)

    path = os.path.join(out_dir, "stats.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nСтатистика: {stats}")
    print(f"[OK] {path}")


def run_interactive(faq_questions, faq_answers, vec, faq_matrix) -> None:
    """Інтерактивний режим."""
    print("\nЧат-бот запущено. Введіть повідомлення (або 'quit' для виходу).")
    while True:
        try:
            text = input("\nВи: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue
        process_message(text, faq_questions, faq_answers, vec, faq_matrix)



def main() -> None:
    os.makedirs(OUT_TASK2, exist_ok=True)

    ap = argparse.ArgumentParser(description="Чат-бот (варіант 11)")
    ap.add_argument("--demo", action="store_true", help="Запустити демо-режим")
    args = ap.parse_args()

    print("=" * 60)
    print("task2.py — POS-чат-бот (варіант 11)")
    print("=" * 60)

    print("\nЗавантаження FAQ...")
    faq_questions, faq_answers, vec, faq_matrix = load_faq()
    print(f"  FAQ записів: {len(faq_questions)}")

    if args.demo:
        run_demo(faq_questions, faq_answers, vec, faq_matrix)
        run_stats(OUT_TASK2)
    else:
        run_interactive(faq_questions, faq_answers, vec, faq_matrix)
        run_stats(OUT_TASK2)


if __name__ == "__main__":
    main()
