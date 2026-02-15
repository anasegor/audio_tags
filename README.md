Each speaker segment is annotated using the following JSON schema:

```json
{
  "start": 34.72,
  "end": 42.36,
  "speaker": "spk00",
  "voice": {
    "pitch": ["high" , "mid" , "low"],
    "raspiness": ["hoarse" , "clear"],
    "timbre": ["dull" , "ringing"],
    "depth": ["thin" , "deep"]
  },
  "speech": {
    "emotion": ["emotional" , "monotonous"],
    "tempo": ["fast" , "moderate" , "slow"]
  },
  "demographics": {
    "age_group": ["children's" , "young" , "mature" , "elderly"],
    "gender": ["female" , "male"]
  }
}
```

[VoxConverse Dataset] (https://huggingface.co/datasets/diarizers-community/voxconverse)
