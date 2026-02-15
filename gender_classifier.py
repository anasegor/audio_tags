import json
import os
import numpy as np
import torch
import json
import soundfile as sf
from collections import defaultdict
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


class VoiceAnalyzer:
    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1
        self.device = device
        self.gender_model_name = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.gender_model_name)
        self.gender_model = AutoModelForAudioClassification.from_pretrained(self.gender_model_name)

        if torch.cuda.is_available():
            self.gender_model = self.gender_model.cuda()

        self.gender_model.eval()

    def predict_gender(self, audio_array, sr):
        inputs = self.feature_extractor(
            audio_array,
            sampling_rate=sr,
            return_tensors="pt",
            padding=True
        )

        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.gender_model(**inputs).logits

        predicted_id = torch.argmax(logits, dim=-1).item()
        label = self.gender_model.config.id2label[predicted_id]

        return label.lower()
    
    def analyze_voice(self, audio_array, sr=16000):
        tmp_path = "current_segment_internal.wav"
        sf.write(tmp_path, audio_array, sr)

        try:
            results = {}
            gender = self.predict_gender(audio_array, sr)
            results["gender"] = gender
            return results
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def process_local_voxconverse(
    wav_dir, ann_dir, analyzer, out_dir="json_out1", max_sec=20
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
            speaker_map[seg["speaker"]].append({
                "start": seg["start"],
                "end": seg["end"],
                "pitch": seg.get("voice", {}).get("pitch"),
                "raspiness": seg.get("voice", {}).get("raspiness"),
                "timbre": seg.get("voice", {}).get("timbre"),
                "depth": seg.get("voice", {}).get("depth"),
                "emotion": seg.get("speech", {}).get("emotion"),
                "tempo": seg.get("speech", {}).get("tempo"),
                "age_group": seg.get("demographics"),
            })

        for spk_id, segments in speaker_map.items():
            speaker_audio_chunks = []
            current_duration = 0.0

            for seg_data in segments:
                start = seg_data["start"]
                end = seg_data["end"]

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

            for seg_data in segments:
                file_results.append(
                    {
                        "start": float(seg_data["start"]),
                        "end": float(seg_data["end"]),
                        "speaker": spk_id,
                        "voice": {
                            "pitch": seg_data["pitch"],
                            "raspiness": seg_data["raspiness"],
                            "timbre": seg_data["timbre"],
                            "depth": seg_data["depth"],
                        },
                        "speech": {
                            "emotion": seg_data["emotion"],
                            "tempo":  seg_data["tempo"],
                        },
                        "demographics": {
                            "age_group": seg_data["age_group"],
                            "gender": voice_features.get("gender"),
                        },
                    }
                )

        out_path = os.path.join(out_dir, fname.replace(".wav", ".json"))
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(file_results, f, ensure_ascii=False, indent=2)


my_analyzer = VoiceAnalyzer()

results = process_local_voxconverse(
    wav_dir="wav_out", ann_dir="json_out", analyzer=my_analyzer
)
