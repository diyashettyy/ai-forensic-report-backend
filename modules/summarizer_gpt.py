from transformers import pipeline

summarizer = pipeline('summarization')

def summarizer_model(transcript):
    summary = summarizer(transcript, min_length=20, max_length=130,
                         do_sample=False)
    return summary[0]['summary_text']

