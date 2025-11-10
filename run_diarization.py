import os
import sys

# Ensure project root on sys.path
sys.path.insert(0, r"s:\college\diya-mjorproj")

# Optionally load backend/.env if available for local runs
try:
    from dotenv import load_dotenv
    load_dotenv()
    env_path = os.path.join("backend", ".env")
    if os.path.exists(env_path):
        load_dotenv(dotenv_path=env_path)
except Exception:
    pass

from backend.modules.whisper_local import transcribe_and_diarize

def main():
    audio_arg = os.environ.get("AUDIO", r"backend\dataset\interrogation.mp3")
    audio_path = os.path.normpath(audio_arg)
    try:
        num_speakers = int(os.environ.get("NUM_SPEAKERS", "2"))
    except Exception:
        num_speakers = 2
    model_size = os.environ.get("MODEL_SIZE", "small")

    print(f"Running diarization: audio={audio_path}, num_speakers={num_speakers}, model_size={model_size}")
    txt = transcribe_and_diarize(audio_path, num_speakers=num_speakers, model_size=model_size)
    print("\n----- TRANSCRIPT BEGIN -----\n")
    print(txt)
    print("\n----- TRANSCRIPT END -----")

if __name__ == "__main__":
    main()
