import json
import os
import numpy as np
import librosa
import parselmouth
import torch
import json
import soundfile as sf
from collections import defaultdict


class VoiceAnalyzer:
    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1
        self.device = (
            device if device is not None else (0 if torch.cuda.is_available() else -1)
        )

    def analyze_voice(self, audio_array, sr=16000):
        tmp_path = "current_segment_internal.wav"
        sf.write(tmp_path, audio_array, sr)

        try:
            sound = parselmouth.Sound(tmp_path)
            formant = sound.to_formant_burg()
            results = {}

            pitch = sound.to_pitch()
            f0_values = pitch.selected_array["frequency"]
            valid_f0 = f0_values[f0_values > 0]
            mean_f0 = np.nanmean(valid_f0) if valid_f0.size > 0 else 0

            if mean_f0 < 145:
                results["pitch_label"] = "low"
            elif mean_f0 > 195:
                results["pitch_label"] = "high"
            else:
                results["pitch_label"] = "mid"

            duration = len(audio_array) / sr
            onset_frames = librosa.onset.onset_detect(
                y=audio_array, sr=sr, hop_length=512, backtrack=False
            )
            onset_times = librosa.frames_to_time(onset_frames, sr=sr)
            speech_rate = len(onset_times) / duration  # "слоги в секунду"

            if speech_rate < 2.5:
                tempo_label = "slow"
            elif speech_rate > 4.0:
                tempo_label = "fast"
            else:
                tempo_label = "moderate"

            results["tempo"] = tempo_label

            harmonicity = sound.to_harmonicity()
            hnr_values = harmonicity.values[harmonicity.values > -20]
            hnr = np.nanmean(hnr_values) if hnr_values.size > 0 else 20
            results["is_raspy"] = "hoarse" if hnr < 15 else "clear"

            f0_std = np.std(valid_f0) if valid_f0.size > 0 else 0
            if mean_f0 > 260:
                results["age_group"] = "children's"
            elif mean_f0 > 180:
                results["age_group"] = "young"
            elif mean_f0 < 135 and f0_std > 25:
                results["age_group"] = "elderly"
            else:
                results["age_group"] = "mature"

            centroid = np.mean(librosa.feature.spectral_centroid(y=audio_array, sr=sr))
            results["timbre"] = "ringing" if centroid > 3000 else "dull"
            results["depth"] = "deep" if mean_f0 < 160 else "thin"

            f0_range = (
                np.nanmax(valid_f0) - np.nanmin(valid_f0) if valid_f0.size > 0 else 0
            )
            energy_std = np.std(librosa.feature.rms(y=audio_array))
            results["emotion"] = (
                "emotional" if f0_range > 80 and energy_std > 0.02 else "monotonous"
            )

            return results
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def process_local_voxconverse(
    wav_dir, ann_dir, analyzer, out_dir="json_out", max_sec=20
):
    os.makedirs(out_dir, exist_ok=True)

    for fname in os.listdir(wav_dir):
        if not fname.endswith(".wav"):
            continue
        file_results = []
        wav_path = os.path.join(wav_dir, fname)
        ann_path = os.path.join(ann_dir, fname.replace(".wav", ".json"))

        if not os.path.exists(ann_path):
            continue

        audio_data, sr = sf.read(wav_path)
        if audio_data.ndim == 2:
            audio_data = np.mean(audio_data, axis=1)

        # if sr != 16000:
        #     audio_data = librosa.resample(audio_data, sr, 16000)
        #     sr = 16000

        with open(ann_path, "r", encoding="utf-8") as f:
            annotations = json.load(f)

        speaker_map = defaultdict(list)
        for seg in annotations:
            speaker_map[seg["speaker"]].append((seg["start"], seg["end"]))

        for spk_id, segments in speaker_map.items():
            speaker_audio_chunks = []
            current_duration = 0.0

            for start, end in segments:
                start_idx = int(start * sr)
                end_idx = int(end * sr)
                chunk = audio_data[start_idx:end_idx]
                speaker_audio_chunks.append(chunk)

                current_duration += end - start
                if current_duration >= max_sec:
                    break

            if not speaker_audio_chunks:
                continue

            combined_audio = np.concatenate(speaker_audio_chunks)

            voice_features = analyzer.analyze_voice(combined_audio, sr)
            for start, end in segments:
                file_results.append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "speaker": spk_id,
                        "voice": {
                            "pitch": voice_features.get("pitch_label"),
                            "raspiness": voice_features.get("is_raspy"),
                            "timbre": voice_features.get("timbre"),
                            "depth": voice_features.get("depth"),
                        },
                        "speech": {
                            "emotion": voice_features.get("emotion"),
                            "tempo": voice_features.get("tempo"),
                        },
                        "demographics": voice_features.get("age_group"),
                    }
                )

            out_path = os.path.join(out_dir, fname.replace(".wav", ".json"))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(file_results, f, ensure_ascii=False, indent=2)


my_analyzer = VoiceAnalyzer()

results = process_local_voxconverse(
    wav_dir="wav_out", ann_dir="ann_out", analyzer=my_analyzer
)
