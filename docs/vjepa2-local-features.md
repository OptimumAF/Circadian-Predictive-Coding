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

## Reuse a saved frozen feature report

```powershell
python -m scripts.run_vjepa2_local_features --saved-report frozen-video-features.json `
  --saved-report-sha256 $knownReportSha256 --clip ordered-rgb.npy --output reused-features.json
```

Supply the SHA-256 recorded independently when the original complete
encoder report was published. The readback validates the pinned encoder
configuration, source provenance, ordered RGB bytes and exact float32
feature digest. Equal repeated records can share an entry. Conflicting
records for the same input or changed frame order are refused.

The output contains the original feature provenance and a separate
cached-read measurement. The readback performs zero native model loads
and zero encoder forwards. Original encoder timings remain in the
digest-pinned source report.

The saved CPU report from #526 returned both independently captured
clips in A/B/A request order. All three identities and feature vectors
matched exactly. The cached lookup took 5.248 ms after input loading,
and the fresh process took 0.202 seconds including file IO and output.
No model or encoder was loaded. The original source and both clip
hashes matched before and after the read.

## Fixed CPU result

One verified checkpoint load and three native forwards returned three finite
1,024-value feature vectors. The repeated input produced bit-identical vectors.
A fixed alternate input produced a different digest. The three encoder calls
took 3.02, 2.71 and 2.87 seconds. Asset verification took 2.21 seconds and
loading took 2.76 seconds. Sampled peak process RSS was 1,615,159,296 bytes.
The one-time 1,303,947,864-byte download took 71.90 seconds and was outside the
15.76-second host inference qualification. All inputs were generated RGB
clips. [Frozen protocol and run evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/526#issuecomment-7393003803).
