import os
import torch
from typing import Optional, List, Dict, Any, cast

# Lazy-load FLAN-T5 model and tokenizer to avoid import-time failures
_FLAN_MODEL_NAME = "google/flan-t5-base"
_tokenizer = None
_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _try_load_model() -> bool:
    """
    Attempt to load the FLAN-T5 tokenizer and model lazily.
    Returns True if loaded successfully, False otherwise.
    """
    global _tokenizer, _model
    if _tokenizer is not None and _model is not None:
        return True

    # Honor HF_ENABLE env. If not enabled, skip loading transformer models entirely.
    hf_enable = os.getenv("HF_ENABLE", "").lower() in ("1", "true", "yes", "on")
    if not hf_enable:
        return False

    try:
        # Import transformers only when needed
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM  # type: ignore

        _tokenizer = AutoTokenizer.from_pretrained(_FLAN_MODEL_NAME, use_fast=True)
        _model = AutoModelForSeq2SeqLM.from_pretrained(_FLAN_MODEL_NAME).to(_device)
        return True
    except Exception:
        # Any failure (missing optional modules, incompatible versions, etc.)
        _tokenizer = None
        _model = None
        return False


def _generate_with_flan(prompt: str, max_new_tokens: int = 220) -> Optional[str]:
    """
    Helper that runs generation if model is available, else returns None.
    """
    if not _try_load_model():
        return None

    assert _tokenizer is not None and _model is not None
    inputs = _tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    outputs = _model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=4,
        do_sample=False,
        early_stopping=True,
    )
    return _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def _fallback_extractive_summary(text: str, max_sentences: int = 6) -> str:
    """
    Very simple extractive summary fallback: split by sentence terminators, pick
    the longest/top sentences up to max_sentences.
    """
    if not text:
        return ""

    # Naive sentence split
    import re

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return text.strip()[:800]

    # Rank by length (as a crude importance proxy)
    ranked = sorted(sentences, key=lambda s: len(s), reverse=True)
    selected = ranked[:max_sentences]
    # Keep original order for readability
    ordered = [s for s in sentences if s in selected][:max_sentences]
    return " ".join(ordered)


def _fallback_answer(transcript: str, question: str) -> str:
    """
    Simple heuristic QA fallback:
    - If any sentence contains a keyword from the question, return that sentence.
    - Else return default 'Details not provided...' message.
    """
    if not transcript or not question:
        return "Details not provided in the transcript."

    import re

    # Extract keywords (alphanumeric words > 3 chars)
    keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9']+", question) if len(w) >= 4]
    if not keywords:
        keywords = [w.lower() for w in re.findall(r"[A-Za-z0-9']+", question)]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", transcript) if s.strip()]
    for sent in sentences:
        low = sent.lower()
        if any(kw in low for kw in keywords):
            return sent

    return "Details not provided in the transcript."


def answer_question(transcript: str, question: str, max_new_tokens: int = 500) -> str:
    """
    Answer a user question based only on the transcript.
    Tries FLAN-T5 first; if unavailable, uses a heuristic fallback.
    """
    if not transcript or not transcript.strip() or not question or not question.strip():
        return "Details not provided in the transcript."

    prompt = f"""
You are an expert forensic assistant.
Answer the user's question based ONLY on the transcript below.
Do NOT invent or assume any details not present in the transcript.
If the transcript does not contain enough information, reply exactly:
'Details not provided in the transcript.'

Transcript:
{transcript}

Question:
{question}

Answer factually:
""".strip()

    generated = _generate_with_flan(prompt, max_new_tokens=max_new_tokens)
    if generated is None or not generated.strip():
        return _fallback_answer(transcript, question)

    # Basic guard
    ans = generated.strip()
    if len(ans) < 3:
        return _fallback_answer(transcript, question)
    return ans


def summarize_transcript(transcript: str, max_new_tokens: int = 220) -> str:
    """
    Produce an executive summary of the transcript.
    Tries FLAN-T5 first; if unavailable, uses a simple extractive fallback.
    """
    if not transcript or not transcript.strip():
        return ""

    prompt = f"""
You are an expert forensic summarizer.
Create a concise executive summary (about 150-200 words) of the following transcript.
Focus on the most important facts, timeline, key entities, and critical observations.
Avoid speculation. Use clear professional language.

Transcript:
{transcript}

Executive Summary:
""".strip()

    generated = _generate_with_flan(prompt, max_new_tokens=max_new_tokens)
    if generated is None or not generated.strip():
        return _fallback_extractive_summary(transcript, max_sentences=6)
    return generated.strip()


# ---------------- New: Structured section generation (summary + findings + recommendations) ----------------

def _normalize_transcript_for_analysis(text: str) -> str:
    """
    Strip 'SPEAKER N HH:MM(:SS)?' prefixes and normalize spacing so
    extractive heuristics don't surface boilerplate metadata.
    """
    import re
    lines = []
    for raw in (text or "").splitlines():
        # Remove prefix like: "SPEAKER 1 0:00:15 " or "SPEAKER 2 10:45 "
        s = re.sub(r"^\s*SPEAKER\s+\d+\s+\d{1,2}:\d{2}(?::\d{2})?\s+", "", raw.strip())
        # Also remove any leftover "SPEAKER N" at line start
        s = re.sub(r"^\s*SPEAKER\s+\d+\s+", "", s)
        lines.append(s)
    return "\n".join(lines).strip()

def _strip_metadata_tokens(s: str) -> str:
    """
    Remove leftover 'SPEAKER N' tokens and time codes anywhere in the sentence.
    Collapse extra whitespace.
    """
    import re
    s = re.sub(r"\bSPEAKER\s+\d+\b", "", s)
    s = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", "", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()

def _parse_json_safe(text: str) -> Optional[Dict[str, Any]]:
    import json, re
    if not text:
        return None
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try to extract the first JSON object
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            blob = text[start : end + 1]
            return json.loads(blob)
    except Exception:
        return None
    return None


def _split_sentences(text: str) -> List[str]:
    import re
    if not text:
        return []
    # simple sentence splitter
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s and s.strip()]
    # dedupe consecutive duplicates
    out = []
    last = None
    for s in sents:
        if s != last:
            out.append(s)
            last = s
    return out


def _rank_sentences_tfidf(sentences: List[str]) -> List[float]:
    if not sentences:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        import numpy as np  # type: ignore

        vec = TfidfVectorizer(
            max_features=4096,
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        X = vec.fit_transform(sentences)  # (n, f)
        # score by L1 norm (sum of TF-IDF weights per row) for stability across backends
        # Use toarray() to avoid static typing issues with sparse matrices in some linters.
        scores = np.asarray(cast(Any, X).toarray().sum(axis=1)).ravel().astype(float).tolist()
    except Exception:
        # fallback: length heuristic
        scores = [len(s) for s in sentences]
    # add small boosts for investigative cues
    import re
    boosts = []
    for s in sentences:
        b = 0.0
        low = s.lower()
        if re.search(r"\b\d{1,2}[:.]\d{2}\b", s):  # time pattern like 10:45
            b += 0.1
        for kw in ("cctv", "photo", "video", "camera", "fingerprint", "dna", "weapon", "alibi", "confess", "threat", "rob", "steal"):
            if kw in low:
                b += 0.05
        boosts.append(b)
    return [a + b for a, b in zip(scores, boosts)]


def _similar(a: str, b: str) -> float:
    # simple token overlap similarity
    import re
    wa = set(re.findall(r"[A-Za-z0-9']+", a.lower()))
    wb = set(re.findall(r"[A-Za-z0-9']+", b.lower()))
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    union = len(wa | wb)
    return inter / union if union else 0.0


def _select_top_diverse(sentences: List[str], scores: List[float], k: int, sim_threshold: float = 0.6) -> List[int]:
    if not sentences:
        return []
    idxs = list(range(len(sentences)))
    idxs.sort(key=lambda i: scores[i], reverse=True)
    selected: List[int] = []
    for i in idxs:
        if len(selected) >= k:
            break
        good = True
        for j in selected:
            if _similar(sentences[i], sentences[j]) >= sim_threshold:
                good = False
                break
        if good:
            selected.append(i)
    # keep original order for readability
    selected.sort()
    return selected


def _build_summary_from_sentences(sentences: List[str], target_min: int = 130, target_max: int = 220) -> str:
    if not sentences:
        return ""
    words = 0
    out: List[str] = []
    for s in sentences:
        w = len(s.split())
        if words < target_max:
            out.append(s)
            words += w
        if words >= target_min:
            break
    return " ".join(out).strip()


def _extract_entities_simple(text: str) -> Dict[str, List[str]]:
    import re
    ents: Dict[str, List[str]] = {"PERSON": [], "TIME": [], "LOCATION": []}
    norm = _normalize_transcript_for_analysis(text)

    # Times: support HH:MM or HH:MM:SS
    ents["TIME"] = list(dict.fromkeys(re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", norm)))

    # Crude person/location candidates: Capitalized words/bigrams (post-normalization)
    candidates = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b", norm)

    # Filter very common discourse words and sentence-initial verbs
    stop = {
        "SPEAKER", "I", "We", "He", "She", "It", "They",
        "Okay", "Alright", "Just", "Please", "Fine", "Sir",
        "Sit", "Look", "Then", "Because", "Really",
        "Do", "You", "Your", "What", "What's", "Give"
    }
    c2 = [c for c in candidates if c not in stop]

    # Heuristic: treat any remaining candidate as PERSON; in real code, use spaCy if available
    ents["PERSON"] = list(dict.fromkeys(c2))[:10]
    # No reliable location extraction without NER; leave empty
    return ents


def _findings_from_text(transcript: str, max_items: int = 6) -> List[str]:
    norm = _normalize_transcript_for_analysis(transcript)
    sentences = _split_sentences(norm)
    if not sentences:
        return []
    scores = _rank_sentences_tfidf(sentences)
    sel = _select_top_diverse(sentences, scores, k=max_items)
    # Clean metadata tokens from selected sentences
    cleaned: List[str] = []
    for i in sel:
        cleaned.append(_strip_metadata_tokens(sentences[i]))
    return cleaned


def _recommendations_from_findings(findings: List[str], transcript: str, max_items: int = 5) -> List[str]:
    import re
    recs: List[str] = []
    norm = _normalize_transcript_for_analysis(transcript)
    text = norm.lower()
    ents = _extract_entities_simple(norm)
    times = ents.get("TIME", [])
    persons = ents.get("PERSON", [])

    def add(r: str):
        if r not in recs and len(recs) < max_items:
            recs.append(r)

    # CCTV / visual evidence
    if any(k in text for k in ("cctv", "photo", "video", "camera")):
        if times:
            add(f"Obtain and review CCTV/visual evidence around {', '.join(times[:2])} to verify movements.")
        else:
            add("Obtain and review CCTV/visual evidence near key timestamps to verify movements.")

    # Forensics
    if any(k in text for k in ("fingerprint", "dna", "forensic", "weapon", "blood")):
        add("Request and verify forensic reports (e.g., fingerprints, DNA, weapon analysis) and confirm chain of custody.")

    # Alibi/verification
    if any(k in text for k in ("alibi", "friend", "nearby", "lives", "witness", "statement")):
        if persons:
            add(f"Re-contact and verify statements from involved individuals (e.g., {', '.join(persons[:2])}).")
        else:
            add("Re-contact and verify statements from involved individuals to reconcile discrepancies.")

    # Timeline/geo
    if times:
        add(f"Cross-check subject movement against phone/location records at {', '.join(times[:2])}.")

    # If still fewer than 3–5, backfill with general but relevant steps
    general = [
        "Compile a concise timeline of events with corroborating evidence references.",
        "Document any inconsistencies and prepare follow-up interview questions.",
        "Escalate for specialized analysis if patterns match known incidents.",
    ]
    for g in general:
        add(g)
        if len(recs) >= max_items:
            break

    return recs


def generate_report_sections(transcript: str, max_findings: int = 6, max_recommendations: int = 5) -> Dict[str, Any]:
    """
    Generate structured report sections grounded in the transcript.
    Tries FLAN-T5 JSON generation first (if enabled); falls back to extractive + rules.
    Returns dict with keys: executive_summary (str), key_findings (List[str]), recommendations (List[str])
    """
    transcript = (transcript or "").strip()
    if not transcript:
        return {"executive_summary": "", "key_findings": [], "recommendations": []}

    # 1) Try JSON-guided FLAN-T5 generation (if available)
    prompt = f"""
You are an expert forensic analyst. Read the transcript and produce a single JSON object with the following keys:
- executive_summary: string of about 150-200 words, concise, objective, strictly grounded in the transcript.
- key_findings: array of 4-6 short bullet strings capturing the most critical facts/events/evidence.
- recommendations: array of 3-5 actionable next steps tailored to the transcript (no generic boilerplate).

Rules:
- Use only information present in the transcript. Do not invent facts. If something is missing, omit it.
- Return ONLY valid JSON, no extra commentary or code fencing.

Transcript:
{transcript}

JSON:
""".strip()

    generated = _generate_with_flan(prompt, max_new_tokens=512)
    if generated:
        obj = _parse_json_safe(generated)
        if isinstance(obj, dict):
            exec_sum = obj.get("executive_summary") or ""
            findings = obj.get("key_findings") or []
            recs = obj.get("recommendations") or []
            # basic type guards
            if not isinstance(findings, list):
                findings = []
            if not isinstance(recs, list):
                recs = []
            # if FLAN returns thin/empty content, fall through to heuristics to enrich
            if len(exec_sum.split()) >= 60 and findings and recs:
                return {
                    "executive_summary": str(exec_sum).strip(),
                    "key_findings": [str(x).strip() for x in findings if str(x).strip()][:max_findings],
                    "recommendations": [str(x).strip() for x in recs if str(x).strip()][:max_recommendations],
                }

    # 2) Heuristic fallback: extractive summary + ranked findings + rule-based recs
    findings = _findings_from_text(transcript, max_items=max_findings)
    # Build summary from top findings while respecting word targets
    summary = _build_summary_from_sentences(findings, target_min=130, target_max=220)
    if not summary:
        summary = _fallback_extractive_summary(transcript, max_sentences=6)

    recs = _recommendations_from_findings(findings, transcript, max_items=max_recommendations)
    return {
        "executive_summary": summary.strip(),
        "key_findings": findings[:max_findings],
        "recommendations": recs[:max_recommendations],
    }
