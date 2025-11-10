
from backend.modules import whisper_local
from modules import processing
from modules import summarizer_bart
from modules import bart
from modules import bart_fine_tuned
from modules import bartflant5
import os
os.environ["SPEECHBRAIN_LOCAL_CACHE"] = "1"
os.environ["SPEECHBRAIN_LOCAL_STRATEGY"] = "copy"
os.environ["TORCHAUDIO_USE_TORCHCODEC"] = "0"

# Input audio
audio_path = r"dataset/reporting_crime.mp3"
num_speakers = 2
model_size = 'small'  # Using cached model

transcript = whisper_local.transcribe_and_diarize(audio_path, num_speakers, model_size)

print(transcript)
print()
cleaned_transcript=processing.clean_text(transcript)

# Print transcript
# print(cleaned_transcript)

# summary = summarizer_bart.summarizer_model(transcript)
# print("Important Overview:\n", summary)
#
# print()
# gpt=summarizer_gpt.summarizer_model(cleaned_transcript)
#
# print(gpt)

summaryBart=bart.summarizer_model(cleaned_transcript)
print("\n\n----- CASE SUMMARY / INCIDENT OVERVIEW -----\n")
print(summaryBart)

print()

summaryBartFineTuned=bart_fine_tuned.summarizer_model(cleaned_transcript)
print(summaryBartFineTuned)

# summaryBartFlan = bartflant5.summarize_investigative_transcript(cleaned_transcript)
# print(summaryBartFlan)

def interactive_qa(transcript):
    print("\n--- Ask questions about the transcript ---\n")
    while True:
        user_question = input("Question (or type 'exit' to quit): ").strip()
        if user_question.lower() in ["exit", "quit"]:
            print("Ending session.")
            break

        answer = bartflant5.answer_question(transcript, user_question)
        print("\nAnswer:\n", answer)
        print("\n-------------------------------\n")

# Call interactive Q&A with your cleaned transcript
interactive_qa(cleaned_transcript)
