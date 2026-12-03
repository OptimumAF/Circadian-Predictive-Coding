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

## Fixed CPU result

One verified checkpoint load and three native forwards returned three finite
1,024-value feature vectors. The repeated input produced bit-identical vectors.
A fixed alternate input produced a different digest. The three encoder calls
took 3.02, 2.71 and 2.87 seconds. Asset verification took 2.21 seconds and
loading took 2.76 seconds. Sampled peak process RSS was 1,615,159,296 bytes.
The one-time 1,303,947,864-byte download took 71.90 seconds and was outside the
15.76-second host inference qualification. All inputs were generated RGB
clips. [Frozen protocol and run evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/526#issuecomment-7393003803).

## Scene-disjoint motion probe

Use the same pinned encoder and the existing wide categorical least-squares
classifier on the fixed synthetic motion fixture. One arm receives L2-normalized
pooled encoder features. The conventional arm receives the signed displacement
of a visible red marker in the same RGB inputs. This baseline uses an explicit
prior about which visual entity moves.

```powershell
python -m scripts.run_vjepa2_motion_probe --describe
python -m scripts.run_vjepa2_motion_probe --model-dir path-to-pinned-files --output motion-probe.json
```

Both arms fit eight clips from four complete TRAIN scenes. Two new development
scenes supply four clips. Each scene appears once in each direction using the
same frames in reverse order. The development encoder begins after both
classifiers fit. The output records exact clips and features, both train-fit
costs, and per-row development labels and probabilities. Downstream reliability
on natural video, sequential adaptation and final evaluation remain separate.
