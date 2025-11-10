import spacy

nlp = spacy.load("en_core_web_sm")

def clean_text(transcript):
    doc = nlp(transcript)
    sentences = [sent.text.strip() for sent in doc.sents]
    unique_sentences = []
    seen_sentences = set()
    for sentence in sentences:
        if sentence not in seen_sentences:
            unique_sentences.append(sentence)
            seen_sentences.add(sentence)
    return " ".join(unique_sentences)


