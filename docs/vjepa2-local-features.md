# Pinned local V-JEPA 2 features

[Lane decision and total observed costs](reports/vjepa2-world-models.md)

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

### Observed CPU comparison

| Readout | Development accuracy | Mean cross-entropy | TRAIN fit rank |
| --- | ---: | ---: | ---: |
| Frozen V-JEPA 2 | 3/4 | 0.464601 | 8 |
| Signed RGB marker displacement | 4/4 | 0.277267 | 2 |

The encoder missed the first positive direction, assigning it probability
0.481159. The RGB baseline has access to a known color cue in this fixture.
The two held-out scene pairs support only this comparison. No configuration
was adjusted after scoring.

One load and 12 forwards (48 frames) returned. Both least-squares fits used
the same eight TRAIN labels, and both scored all four development clips.
There were no gradient updates, network retrievals or final-evaluation rows.
Asset verification, model loading and encoder forwards took 3.007, 3.293 and
38.304 seconds respectively. Sampled process RSS peaked at 1,626,550,272 bytes.
Host wall time was 47.880 seconds.

The fixed protocol has SHA-256
`082ff53d11dcf86561c14015b25d824f94acb09859c622261884dbbad970e1ef`.
The 409,233-byte report has SHA-256
`bea5fba9de9cbfac1ad65ef4f302c176e15ce8bbde03e862b41dab0c91b63a38`.
[Protocol and retained evidence](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/528#issuecomment-7393106199).

## Predicting future visual states

Use `python -m scripts.run_vjepa2_line_dynamics --describe` to inspect the
fixed experiment. For the run, supply the same `--model-dir` and a new
`--output` path. The encoder sees four copies of the current synthetic
frame. A real LineNavigation action moves the marker to the next observed
position. Scene composition and goal IDs are disjoint between TRAIN and
development. No encoder forward observes the future from the current clip.

The two least-squares arms predict a residual change in the normalized
pooled vector. The conditioned arm fits one mean residual per action. The
blind arm fits one mean residual across both actions, using exactly the
same TRAIN transitions. Recursive forecasts feed each predicted vector
back into the next forecast without re-encoding or resetting it. Held-out
left and right actions from a common state also measure the separation and
direction of the predicted effects against the observed effects.

The output includes each transition, exact clip and feature identities,
role-specific encoder calls and timings, fit exposures and forecast counts.
An observation cache reuses each exact scene and state within this run.
An incomplete report preserves attempted work. This is a synthetic
latent prediction check using fixed teacher trajectories. No learned
controller, imagined policy, encoder update or final evaluation is involved.

### Observed visual dynamics comparison

| Predictor | Mean one-step L2 | Mean recursive L2 | Horizon 1 | Horizon 2 | Horizon 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Action-conditioned | 0.142018 | 0.217825 | 0.187211 | 0.228923 | 0.237341 |
| Action-blind | 0.144489 | 0.215423 | 0.180875 | 0.222719 | 0.242675 |

The common-start left and right actions produced distinct observed vectors
with L2 separation 0.126829. The conditioned prediction separated by
0.057796 and aligned with the observed change at cosine 0.660049. The
blind prediction had zero separation. The conditioned predictor slightly
reduced one-step error but increased mean recursive error. The joint
improvement criterion therefore did not pass on these two development
trajectories. No control success or transfer was measured.

One load and 18 forwards (72 frames) returned. The run used 16 real
LineNavigation owners, 20 steps, two fits on the same 12 TRAIN rows,
28 forecasts and 24 exact observation cache hits. Asset verification
and model loading took 2.402 and 3.643 seconds. Host wall time was
58.372 seconds and sampled peak process RSS was 1,625,366,528 bytes.
There were no gradient updates, network retrievals or final-evaluation
observations.

The 620,181-byte report has SHA-256
`c3addb08c23ab1962b2d863f7f1334e2e9d87bc93c181eb44f9d40a008753d68`.
[Fixed protocol and measured limits](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/530#issuecomment-7393395109).

## State-dependent line dynamics from saved TRAIN features

**Historical example only.** [#552 used its single authorized attempt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552#issuecomment-7395351032).
[The integrated decision](reports/vjepa2-world-models.md#what-the-comparisons-support)
requires renewed explicit authorization before any retry.

The expected SHA-256 came from the [original #530 receipt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/530#issuecomment-7393450214)
above. The loader checked that independent digest and the rendered clip
identities before reusing ten normalized TRAIN observations. The two
mean-residual controls and two state-dependent ridge predictors shared
twelve TRAIN transitions. Each pair included an action-conditioned and
an action-blind fit. The fresh development scenes required the same
pinned native checkpoint.

```powershell
python -m scripts.run_vjepa2_line_dynamics --cached-train --describe
python -m scripts.run_vjepa2_line_dynamics --cached-train --train-cache original-run.json --train-cache-sha256 <expected-digest> --model-dir <pinned-dir> --output fresh-dynamics.json
```

All four fits completed. The launcher omitted the retained dependency
directory, so the offline Transformers import failed before any fresh
development forecast. The [dependency check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/552#issuecomment-7395412786)
later resolved the entry points without loading a model. The earlier
mean-residual results remain the visual reference.
