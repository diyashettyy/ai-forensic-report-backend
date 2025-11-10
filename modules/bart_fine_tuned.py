from transformers import pipeline, AutoTokenizer

# Choose a conversation-tuned model
model_name = "philschmid/bart-large-cnn-samsum"
summarizer = pipeline("summarization", model=model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

def chunk_text(text, max_tokens=900, overlap=50):
    tokens = tokenizer.encode(text, truncation=False)
    for i in range(0, len(tokens), max_tokens - overlap):
        chunk = tokens[i:i + max_tokens]
        yield tokenizer.decode(chunk, skip_special_tokens=True)

def summarizer_model(transcript, min_length=30, max_length=120):
    summaries = []
    for chunk in chunk_text(transcript):
        summary = summarizer(
            chunk,
            min_length=min_length,
            max_length=max_length,
            do_sample=False
        )
        summaries.append(summary[0]['summary_text'])
    return " ".join(summaries)
