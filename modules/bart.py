from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Use BART summarization model directly without transformers.pipeline to avoid lazy import issues
MODEL_NAME = "philschmid/bart-large-cnn-samsum"

_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = _model.to(_device)


def summarizer_model(transcript: str) -> str:
    """
    Summarize transcript using BART without relying on transformers.pipeline,
    which can raise lazy import errors in some environments.
    """
    if not transcript or not transcript.strip():
        return ""

    inputs = _tokenizer(
        transcript,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    summary_ids = _model.generate(
        **inputs,
        max_new_tokens=220,
        min_length=50,
        num_beams=4,
        length_penalty=1.0,
        no_repeat_ngram_size=3,
        early_stopping=True,
    )
    summary = _tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary.strip()
