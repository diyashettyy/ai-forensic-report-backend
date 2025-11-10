from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Load model and tokenizer once (BART CNN)
model_name = 'facebook/bart-large-cnn'
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)


def chunk_text(text, max_tokens=900, overlap=50):

    tokens = tokenizer.encode(text, truncation=False)
    for i in range(0, len(tokens), max_tokens - overlap):
        chunk = tokens[i:i + max_tokens]
        yield tokenizer.decode(chunk, skip_special_tokens=True)


def summarizer_model(transcript, max_new_tokens=120):

    summaries = []

    # Process each chunk individually
    for chunk in chunk_text(transcript):
        prompt = f"""
Summarize the following conversation or transcript by extracting and organizing all key information relevant to an investigation. The summary should include every important topic or fact that helps in understanding what happened, who was involved, when, where, why, and how.

Focus especially on details related to:

Crime or accident description (what happened, how it occurred)

People involved (suspects, victims, witnesses, roles, relationships)

Timeline of events (sequence of actions, key timestamps if mentioned)

Locations (where events occurred or were mentioned)

Evidence or objects (weapons, vehicles, documents, digital traces, etc.)

Motive or cause (intent, reason, or circumstances)

Statements and contradictions (important admissions, denials, or inconsistencies)

Injuries or damages (to people, property, or environment)

Actions taken (by police, medical personnel, or witnesses)

Any missing information or open questions relevant for further investigation

The summary can be lengthy if necessary but must remain clear, structured, and comprehensive.
Use bullet points or section headings for readability, and avoid unnecessary filler text.
{chunk}
Summary:
"""
        inputs = tokenizer(prompt, return_tensors='pt')
        outputs = model.generate(inputs['input_ids'], max_new_tokens=max_new_tokens)
        chunk_summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        summaries.append(chunk_summary)

    # Merge chunk summaries into one final summary
    final_summary = " ".join(summaries)
    return final_summary
