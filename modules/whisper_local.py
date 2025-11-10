import os
import subprocess
import logging
import datetime
from typing import List, Dict, Any, Optional, cast
import torch

from dotenv import load_dotenv
load_dotenv()
# Fallback: try backend/.env if token still missing when importing this module
try:
    if not os.getenv("HUGGINGFACE_TOKEN"):
        import pathlib
        alt_env = pathlib.Path(__file__).parent.parent / ".env"
        if alt_env.exists():
            load_dotenv(dotenv_path=str(alt_env))
except Exception:
    # non-fatal; will just fall back to single-speaker if token remains unset
    pass


# NOTE:
# - This module lazily imports heavy libs inside the function so FastAPI can start
#   even if optional diarization deps are missing. In that case we fall back to
#   single-speaker transcripts instead of crashing.
# - To enable diarization, install whisperx and set a Hugging Face token in env:
#     pip install whisperx
#     set HUGGINGFACE_TOKEN=hf_xxx
#   (PowerShell: $env:HUGGINGFACE_TOKEN="hf_xxx")
# - ffmpeg must be on PATH.


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _fmt_time(secs: float) -> str:
    try:
        s = float(secs)
    except Exception:
        s = 0.0
    return str(datetime.timedelta(seconds=round(s)))


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_hf_token() -> Optional[str]:
    for k in ("HUGGINGFACE_TOKEN", "HF_TOKEN", "HF_API_TOKEN", "HF_AUTH_TOKEN"):
        v = os.getenv(k, "").strip()
        if v:
            return v
    return None


def _ensure_wav(audio_path: str) -> str:
    if audio_path.lower().endswith(".wav"):
        return audio_path
    out_wav = "audio.wav"
    logger.info(f"Converting '{audio_path}' -> '{out_wav}' via ffmpeg")
    result = subprocess.run(["ffmpeg", "-y", "-i", audio_path, out_wav], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"ffmpeg conversion failed: {result.stderr}")
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr}")
    return out_wav


def _load_waveform_dict(path: str) -> Optional[Dict[str, Any]]:
    """
    Best-effort audio loader for pyannote Pipeline input when built-in decoding is unavailable.
    Returns {'waveform': Tensor[C, T], 'sample_rate': int} or None.
    """
    # Try torchaudio first
    try:
        import torchaudio  # type: ignore
        waveform, sr = torchaudio.load(path)
        if waveform.dtype != torch.float32:
            waveform = waveform.to(torch.float32)
        return {"waveform": waveform, "sample_rate": int(sr)}
    except Exception:
        pass

    # Try soundfile (pysoundfile)
    try:
        import soundfile as sf  # type: ignore
        import numpy as np  # type: ignore
        data, sr = sf.read(path, always_2d=True)  # (frames, channels)
        w = torch.from_numpy(data.T).to(torch.float32)  # -> (channels, frames)
        return {"waveform": w, "sample_rate": int(sr)}
    except Exception:
        pass

    # Try librosa (mono)
    try:
        import librosa  # type: ignore
        y, sr = librosa.load(path, sr=None, mono=True)
        w = torch.from_numpy(y).unsqueeze(0).to(torch.float32)  # (1, frames)
        return {"waveform": w, "sample_rate": int(sr)}
    except Exception:
        pass

    return None


def _emit_transcript(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    last_spk: Optional[str] = None
    for s in segments:
        spk = s.get("speaker") or "SPEAKER 1"
        start = s.get("start", 0.0) or 0.0
        text = (s.get("text") or "").strip()
        if not text:
            continue
        if last_spk != spk:
            lines.append(f"\n{spk} {_fmt_time(start)} {text}")
            last_spk = spk
        else:
            if lines:
                lines[-1] = lines[-1] + " " + text
            else:
                lines.append(f"\n{spk} {_fmt_time(start)} {text}")
    transcript = "".join(lines).strip()
    with open("transcript.txt", "w", encoding="utf-8") as f:
        f.write(transcript)
    logger.info(f"Transcript saved ({len(transcript)} chars)")
    return transcript


def _load_whisperx_asr(model_size: str, device: str):
    """
    Load whisperx ASR model with correct compute_type for the device.
    Avoids 'Requested float16 compute type' error on CPU.
    """
    import whisperx  # type: ignore

    # Prefer int8 on CPU, float16 on CUDA (with fallback to float32 if needed)
    primary = "float16" if device == "cuda" else "int8"
    fallbacks = ["float32"] if device == "cuda" else ["float32"]

    last_err = None
    for ct in [primary] + fallbacks:
        try:
            logger.info(f"[whisperx] load_model(model_size={model_size}, device={device}, compute_type={ct})")
            return whisperx.load_model(model_size, device=device, compute_type=ct)
        except Exception as e:
            last_err = e
            logger.warning(f"[whisperx] load_model failed for compute_type={ct}: {e}")
    raise RuntimeError(f"Failed to load whisperx ASR model: {last_err}")


def _build_pyan_diarization_turns(audio_path: str, num_speakers: int):
    """
    Run pyannote.audio 3.x speaker diarization pipeline and return list of turns:
    [{start: float, end: float, label: str}, ...]
    """
    token = _get_hf_token()
    if not token:
        raise RuntimeError("Hugging Face token not found (set HUGGINGFACE_TOKEN in env)")

    try:
        from pyannote.audio import Pipeline  # type: ignore
    except Exception as e:
        raise RuntimeError(f"pyannote.audio import failed: {e}")

    logger.info("[pyannote] loading 'pyannote/speaker-diarization-3.1' pipeline")
    model_id = "pyannote/speaker-diarization-3.1"
    pipeline = None
    last_err: Optional[Exception] = None
    # Try without token first (env var may be picked up), then different arg names across versions
    for kwargs in ({}, {"token": token}, {"use_auth_token": token}):
        try:
            pipeline = Pipeline.from_pretrained(model_id, **kwargs)
            break
        except TypeError as e:
            last_err = e
            continue
        except Exception as e:
            last_err = e
            continue
    if pipeline is None:
        raise RuntimeError(f"Failed loading pyannote pipeline: {last_err}")

    # num_speakers provides a hard constraint. If you want a range, we could expose min/max.
    inp = _load_waveform_dict(audio_path) or audio_path
    diarization = pipeline(inp, num_speakers=num_speakers)

    turns = []
    try:
        # itertracks with yield_label=True yields (Segment, track, label)
        for turn, _, spk_label in diarization.itertracks(yield_label=True):
            turns.append({
                "start": float(turn.start),
                "end": float(turn.end),
                "label": str(spk_label),
            })
    except Exception as e:
        raise RuntimeError(f"pyannote diarization iteration failed: {e}")

    logger.info(f"[pyannote] diarization ok: turns={len(turns)}")
    return turns


def _assign_speakers_by_overlap(segments: List[Dict[str, Any]], turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    For each ASR segment (start/end), pick the diarization turn with maximum overlap.
    Map pyannote labels to 'SPEAKER N' deterministically by first occurrence.
    """

    def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
        start = max(a0, b0)
        end = min(a1, b1)
        return max(0.0, end - start)

    label_to_idx: Dict[str, int] = {}
    next_idx = 1

    def _speaker_name(label: str) -> str:
        nonlocal next_idx
        if label not in label_to_idx:
            label_to_idx[label] = next_idx
            next_idx += 1
        return f"SPEAKER {label_to_idx[label]}"

    for s in segments:
        seg_start = float(s.get("start", 0.0) or 0.0)
        seg_end = float(s.get("end", seg_start + 0.0001) or (seg_start + 0.0001))

        best_label: Optional[str] = None
        best_ov = 0.0
        for t in turns:
            ov = _overlap(seg_start, seg_end, float(t["start"]), float(t["end"]))
            if ov > best_ov:
                best_ov = ov
                best_label = str(t["label"])

        if best_label is not None and best_ov > 0.0:
            s["speaker"] = _speaker_name(best_label)
        else:
            # No overlap: default to SPEAKER 1 for continuity
            s["speaker"] = "SPEAKER 1"

    return segments


# --- Fallback diarization using SpeechBrain embeddings + KMeans (no gated models required) ---
def _diarize_by_embeddings(
    audio_path: str,
    segments: List[Dict[str, Any]],
    num_speakers: int,
    device: str,
) -> List[Dict[str, Any]]:
    """
    Cluster ASR segments into speakers using SpeechBrain ECAPA embeddings + KMeans.
    Requires: speechbrain, scikit-learn, torchaudio (or librosa as a backup).
    """
    # Load mono waveform at 16kHz
    sr_target = 16000
    waveform_1d = None
    try:
        import torchaudio  # type: ignore

        wav, sr = torchaudio.load(audio_path)  # (channels, time)
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)  # average to mono
        else:
            wav = wav[0:1, :]  # ensure shape (1, time)
        if int(sr) != sr_target:
            resamp = torchaudio.transforms.Resample(orig_freq=int(sr), new_freq=sr_target)
            wav = resamp(wav)
        waveform_1d = wav.squeeze(0)  # (time,)
    except Exception:
        # Fallback to librosa
        try:
            import librosa  # type: ignore
            import numpy as np  # type: ignore

            y, sr = librosa.load(audio_path, sr=sr_target, mono=True)
            waveform_1d = torch.from_numpy(y).to(torch.float32)
        except Exception as e:
            raise RuntimeError(f"Failed to load audio for embedding diarization: {e}")

    # Load SpeechBrain encoder (use local savedir if available to avoid re-downloads)
    try:
        # Prefer new inference module (pretrained redirects with deprecation)
        try:
            from speechbrain.inference import EncoderClassifier  # type: ignore
        except Exception:
            from speechbrain.pretrained import EncoderClassifier  # type: ignore

        run_opts = {"device": device}
        clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb", run_opts=run_opts
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load SpeechBrain ECAPA model: {e}")

    # Build embeddings for each ASR segment
    embs = []
    valid_idx = []
    min_len = int(0.25 * sr_target)  # at least 250ms
    for idx, s in enumerate(segments):
        start = float(s.get("start", 0.0) or 0.0)
        end = float(s.get("end", start + 0.3) or (start + 0.3))
        if end <= start:
            end = start + 0.3
        b = max(0, int(start * sr_target))
        e = min(waveform_1d.numel(), int(end * sr_target))
        if e <= b:
            continue
        clip = waveform_1d[b:e]  # (time,)
        if clip.numel() < min_len:
            pad = min_len - clip.numel()
            clip = torch.nn.functional.pad(clip, (0, pad))
        # encode_batch expects (batch, time)
        try:
            emb = clf.encode_batch(clip.unsqueeze(0).to(device))  # (1, D)
            emb = emb.squeeze(0).detach().cpu().numpy()  # (D,)
            embs.append(emb)
            valid_idx.append(idx)
        except Exception:
            continue

    if not embs or len(set(valid_idx)) < max(1, num_speakers - 0):
        # Not enough embeddings; default to single speaker
        for s in segments:
            s["speaker"] = "SPEAKER 1"
        return segments

    # Cluster embeddings
    try:
        import numpy as np  # type: ignore
        from sklearn.cluster import KMeans  # type: ignore

        X = np.vstack(embs)
        kmeans = KMeans(n_clusters=num_speakers, random_state=0, n_init=10)
        labels = kmeans.fit_predict(X)  # (N,)
    except Exception as e:
        raise RuntimeError(f"KMeans clustering failed: {e}")

    # Map cluster -> SPEAKER N by first occurrence order
    cluster_to_idx: Dict[int, int] = {}
    next_idx = 1

    def spk_name(lbl: int) -> str:
        nonlocal next_idx
        if lbl not in cluster_to_idx:
            cluster_to_idx[lbl] = next_idx
            next_idx += 1
        return f"SPEAKER {cluster_to_idx[lbl]}"

    # Assign back to segments
    for arr_pos, seg_pos in enumerate(valid_idx):
        segments[seg_pos]["speaker"] = spk_name(int(labels[arr_pos]))

    # Any segments without assignment -> default to nearest previous speaker or SPEAKER 1
    last = "SPEAKER 1"
    for s in segments:
        if not s.get("speaker"):
            s["speaker"] = last
        else:
            last = s["speaker"]
    return segments


def transcribe_and_diarize(audio_path: str, num_speakers: int = 2, model_size: str = "small") -> str:
    """
    Transcribe + diarize (best-effort):
      1) Ensure WAV via ffmpeg
      2) Try whisperx: transcribe -> (align) -> (diarize) -> assign speakers
      3) If whisperx fails, fall back to openai-whisper (single speaker)
    Returns transcript text with lines: 'SPEAKER N HH:MM:SS ...'
    """
    device = _get_device()
    logger.info(f"[transcribe] device={device}, model={model_size}, file={audio_path}")

    audio_path = _ensure_wav(audio_path)

    # Try whisperx path
    try:
        import whisperx  # type: ignore

        # 1) Transcribe with correct compute_type
        model = _load_whisperx_asr(model_size, device)
        trn = model.transcribe(audio_path)
        segs_any = trn.get("segments", [])
        if not isinstance(segs_any, list):
            segs_any = []
        asr_segments = cast(List[Dict[str, Any]], segs_any)
        language = trn.get("language")
        logger.info(f"[whisperx] transcription: segments={len(asr_segments)}, language={language}")

        if not asr_segments:
            # nothing recognized, emit empty
            with open("transcript.txt", "w", encoding="utf-8") as f:
                f.write("")
            return ""

        # 2) Align (best-effort)
        try:
            if language:
                amodel, metadata = whisperx.load_align_model(language_code=language, device=device)
                aligned = whisperx.align(asr_segments, amodel, metadata, audio_path, device=device)
                new_segments = aligned.get("segments")
                if isinstance(new_segments, list):
                    asr_segments = cast(List[Dict[str, Any]], new_segments)
                logger.info(f"[whisperx] alignment ok: segments={len(asr_segments)}")
            else:
                logger.info("[whisperx] alignment skipped (unknown language)")
        except Exception as e:
            logger.warning(f"[whisperx] alignment failed, continue without: {e}")

        # 3) Diarization via pyannote.audio 3.x (best-effort, avoids legacy checkpoints)
        try:
            diar_turns = _build_pyan_diarization_turns(audio_path, num_speakers)
            if diar_turns:
                asr_segments = _assign_speakers_by_overlap(asr_segments, diar_turns)
            else:
                # If no turns returned, try embedding-based diarization
                try:
                    asr_segments = _diarize_by_embeddings(audio_path, asr_segments, num_speakers, device)
                except Exception as ee:
                    logger.warning(f"[embed] diarization failed after empty pyannote, single-speaker: {ee}")
                    for s in asr_segments:
                        s["speaker"] = "SPEAKER 1"
        except Exception as e:
            logger.warning(f"[pyannote] diarization failed: {e}; trying embedding-based diarization")
            try:
                asr_segments = _diarize_by_embeddings(audio_path, asr_segments, num_speakers, device)
            except Exception as ee:
                logger.warning(f"[embed] diarization failed, using single-speaker: {ee}")
                for s in asr_segments:
                    s["speaker"] = "SPEAKER 1"

        return _emit_transcript(asr_segments)

    except Exception as wx_err:
        logger.warning(f"[whisperx] unavailable or failed ({wx_err}); falling back to openai-whisper")

    # Fallback: openai-whisper ASR + try pyannote diarization
    try:
        import whisper  # type: ignore

        logger.info("[whisper] loading model")
        model = whisper.load_model(model_size)
        trn = model.transcribe(audio_path)
        segs_any = trn.get("segments", [])
        if not isinstance(segs_any, list):
            segs_any = []
        asr_segments = cast(List[Dict[str, Any]], segs_any)
        logger.info(f"[whisper] transcription: segments={len(asr_segments)}")

        # Attempt diarization with pyannote even in fallback (openai-whisper ASR)
        try:
            diar_turns = _build_pyan_diarization_turns(audio_path, num_speakers)
            if diar_turns:
                asr_segments = _assign_speakers_by_overlap(asr_segments, diar_turns)
            else:
                # If no turns returned, try embedding-based diarization
                try:
                    asr_segments = _diarize_by_embeddings(audio_path, asr_segments, num_speakers, device)
                except Exception as ee:
                    logger.warning(f"[embed] diarization failed after empty pyannote (fallback): {ee}")
                    for s in asr_segments:
                        s["speaker"] = "SPEAKER 1"
        except Exception as e:
            logger.warning(f"[pyannote] diarization failed in fallback; trying embedding-based diarization: {e}")
            try:
                asr_segments = _diarize_by_embeddings(audio_path, asr_segments, num_speakers, device)
            except Exception as ee:
                logger.warning(f"[embed] diarization failed in fallback, using single-speaker: {e}")
                for s in asr_segments:
                    s["speaker"] = "SPEAKER 1"

        return _emit_transcript(asr_segments)

    except Exception as e:
        logger.error(f"[whisper] transcription failed: {e}")
        with open("transcript.txt", "w", encoding="utf-8") as f:
            f.write("")
        return ""
