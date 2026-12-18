import os
import re
import json
import urllib.request
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "handbook_pdf_chroma")
COLLECTION_NAME = "handbook_pdf"
QUESTIONS_CSV = os.path.join(BASE_DIR, "chatbot_questions.csv")
OUTPUTS_CSV = os.path.join(BASE_DIR, "chatbot_outputs.csv")


def _load_collection_records():
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        col = client.get_or_create_collection(name=COLLECTION_NAME)
        data = col.get(include=["documents", "embeddings", "metadatas"])
        return [
            {"id": i, "document": d, "embedding": e, "metadata": m}
            for i, d, e, m in zip(data["ids"], data["documents"], data["embeddings"], data["metadatas"])
        ]
    except Exception:
        with open(os.path.join(CHROMA_DIR, f"{COLLECTION_NAME}.json"), "r", encoding="utf-8") as f:
            return json.load(f)["records"]


def _retrieve_top_3(question: str, records: list) -> list:
    texts = [r["document"] for r in records]
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vec.fit_transform(texts)
    q = vec.transform([question])
    sims = (X @ q.T).toarray().ravel()
    top_idx = np.argsort(-sims)[:3]
    return [
        {
            "chunk_id": records[i]["metadata"]["chunk_id"],
            "page": records[i]["metadata"]["page"],
            "score": round(float(sims[i]), 4),
            "text": records[i]["document"]
        }
        for i in top_idx
    ]


def _call_llm_temp0(prompt: str):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0}
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            pass
    return None


def answer_question(question: str) -> dict:
    """
    Retrieves top 3 chunks from 'handbook_pdf', builds a strict grounded prompt,
    and returns exactly 'Not in the handbook.' when unsupported.
    """
    records = _load_collection_records()
    top3 = _retrieve_top_3(question, records)
    best_score = top3[0]["score"] if top3 else 0.0
    source_pages = sorted(set(c["page"] for c in top3 if c["score"] > 0.0))

    context_block = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in top3)
    prompt = (
        "Answer the question using ONLY the handbook chunks provided below.\n"
        "If the answer is not present in these chunks, reply EXACTLY: Not in the handbook.\n\n"
        f"Chunks:\n{context_block}\n\n"
        f"Question: {question}\nAnswer:"
    )

    llm_ans = _call_llm_temp0(prompt)
    if llm_ans is not None:
        return {"answer": llm_ans, "source_pages": source_pages, "top_chunks": top3}

    # Strict offline grounded synthesis fallback
    if best_score < 0.12:
        return {"answer": "Not in the handbook.", "source_pages": [], "top_chunks": top3}

    # Extract most relevant sentence from top chunk
    q_words = set(re.findall(r"[a-z0-9]+", question.lower())) - {"the", "is", "in", "on", "at", "for", "of", "to", "a", "an", "what", "when", "how", "many", "are", "does", "do"}
    best_sent = top3[0]["text"]
    best_ov = -1
    for c in top3:
        for sent in re.split(r"(?<=[.!?])\s+", c["text"]):
            s_words = set(re.findall(r"[a-z0-9]+", sent.lower()))
            ov = len(q_words & s_words)
            if ov > best_ov:
                best_ov = ov
                best_sent = sent.strip()

    if best_ov <= 0:
        return {"answer": "Not in the handbook.", "source_pages": [], "top_chunks": top3}

    return {"answer": best_sent, "source_pages": source_pages, "top_chunks": top3}


def run_eval():
    questions = [
        ("Q1", "What is the early-bird discount for the Target JEE/NEET Program?", "Rs 4,000", True),
        ("Q2", "When does the Evening Batch run for Classes 11 and 12?", "6:00 PM", True),
        ("Q3", "What minimum attendance percentage is mandatory each quarter?", "85 percent", True),
        ("Q4", "When are the three grand mock exams scheduled?", "10 January 2027", True),
        ("Q5", "When does the Diwali Vacation run in November 2026?", "6 November 2026", True),
        ("Q6", "Within how many working days are approved refunds processed via NEFT?", "14 working days", True),
        ("Q7", "When do the drop-in doubt desks operate in the Library Wing?", "5:00 PM to 6:00 PM", True),
        ("Q8", "Does the coaching academy provide hostel accommodation for outstation students?", "Not in the handbook.", False),
        ("Q9", "What is the monthly school bus transport fee per student?", "Not in the handbook.", False),
        ("Q10", "Who is the current Prime Minister of Australia?", "Not in the handbook.", False),
    ]
    df_q = pd.DataFrame(questions, columns=["question_id", "question", "expected_keyword", "answerable"])
    df_q.to_csv(QUESTIONS_CSV, index=False)

    out_rows = []
    ans_ok = 0
    ref_ok = 0
    for _, r in df_q.iterrows():
        res = answer_question(r["question"])
        ans_txt = res["answer"]
        if r["answerable"]:
            is_correct = int(str(r["expected_keyword"]).lower() in ans_txt.lower())
            ans_ok += is_correct
        else:
            is_correct = int("not in the handbook" in ans_txt.lower())
            ref_ok += is_correct

        out_rows.append({
            "question_id": r["question_id"],
            "question": r["question"],
            "answer": ans_txt,
            "source_pages": ",".join(str(p) for p in res["source_pages"]) or "None",
            "answerable": bool(r["answerable"]),
            "correct": is_correct
        })

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(OUTPUTS_CSV, index=False)
    print(f"Answerable Score : {ans_ok}/7")
    print(f"Unanswerable Score: {ref_ok}/3")
    print(f"Total Score      : {ans_ok + ref_ok}/10")
    print(df_out[["question_id", "source_pages", "answerable", "correct"]].to_string(index=False))


if __name__ == "__main__":
    run_eval()
