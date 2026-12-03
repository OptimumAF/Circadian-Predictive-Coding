# Pinned local V-JEPA 2 features

Use Meta's [V-JEPA 2 ViT-L checkpoint](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/b3c1679b7c34d3255ef3547f27c7b226aefab26f).
Its model listing declares MIT. The optional command verifies exactly the
pinned Safetensors weights, model configuration and native video-processor
configuration before loading. The weight file is about 1.3 GB. Keep those three
files in a dedicated directory on the project drive.

```powershell
python -m pip install transformers==4.57.6
python -m scripts.run_vjepa2_local_features --describe
python -m scripts.run_vjepa2_local_features --model-dir path-to-pinned-files `
  --clip ordered-rgb.npy --output frozen-video-features.json
```

Use the project's supported Torch and torchvision runtime. The clip is a
C-order NumPy array with four consecutive 256 × 256 RGB uint8 frames, in
chronological order. The command takes those four frames as supplied and
runs the pinned native resize, crop and normalization. It averages the 512
encoder tokens to produce one 1,024-value CPU float32 vector. No class labels,
model download, random fallback, remote code, or predictor training is involved.

Repeat the clip argument up to four times for one verified model load. The
JSON records the feature values, byte digests, input and recipe provenance,
and separate file-verification, loading, preprocessing, encoder and pooling
timings. A later failed clip leaves any earlier completed vectors in the
incomplete report. The feature identity binds the local input and computational
configuration. Cross-platform bitwise reproducibility and downstream task
performance require separate checks.
