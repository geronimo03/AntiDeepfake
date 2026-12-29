# Does an 8 kHz channel change audio deepfake decisions?

A fixed detector may assign a different score to the same person after resampling. How often does that cause a genuine utterance to be flagged as fake, or a spoof to be accepted as real? Do the errors change when we move only the decision threshold, or when we also adapt the classifier?

[Read the pilot findings](pilot/README.md) · [Open the analysis notebook](Missed-deepfakes-lab.ipynb) · [Inspect the protocol](generate_protocols.py) · [Check the metrics](evaluate_robustness.py)

This is a fork-specific extension of [NII AntiDeepfake](https://github.com/nii-yamagishilab/AntiDeepfake). It uses NII's [MMS-300M checkpoint](https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake/tree/7928e119e09f616b2ce698892e00ca22dbaa40bf) and the existing [W2V model](../../models/W2V.py). OpenAI Codex implemented the extension and executed the pilot. The encoder stays frozen throughout.

## Reproduce the CPU pilot

Use Linux x86-64 with Python 3.10, venv, curl, tar and a filesystem that supports sparse files. Run these commands from the repository root. The setup script creates a new environment. For subsequent runs, activate the existing environment and skip setup.

```bash
bash experiments/telephony/setup_cpu.sh
source .venv-telephony/bin/activate
python -m unittest discover -s tests -v
bash experiments/telephony/fetch_pilot.sh

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
python -m experiments.telephony.run \
  --itw telephony-assets/index-128.zip \
  --checkpoint telephony-assets/model.safetensors \
  --limit 128 --max-seconds 2 --seed 1234 --bootstrap 2000 \
  --device cpu --threads 2 --batch-size 8 --out telephony-runs/pilot
python -m experiments.telephony.plot telephony-runs/pilot/results/frozen
```

The [setup script](setup_cpu.sh) uses the Python inference code from the verified Fairseq 0.12.2 source distribution. This avoids compiling unrelated training extensions. The tests use synthetic fixtures and require no checkpoint or speech data.

The [pilot downloader](fetch_pilot.sh) verifies the 1.27 GB model and three byte ranges from the [pinned In-the-Wild ZIP](https://huggingface.co/datasets/mueller91/In-The-Wild/tree/848bdd3a2b6e254ff79ab774c867f202cc6a318f). It stores about 40 MB of archive content at its original offsets in a sparse file. The file reports an apparent size of 8.16 GB. Only the first 128 WAV entries and metadata are available. Do **not** extract the whole sparse ZIP.

If a proxy blocks byte ranges, supply the complete release ZIP from that revision to `--itw`. Its published SHA-256 is `46665f30a6758b45642c659c7e0e80da2ba3d121b064716824a56a010ddf9e1a`. Keep the other flags for the same pilot. For a larger study, use the complete ZIP, change the output directory and remove `--limit`. Removing `--max-seconds` also changes the research question by using full utterances. Long clips may require `--batch-size 1`. CUDA requires a compatible PyTorch and torchaudio installation, plus `--device cuda`.

## Evaluation design

**Data selection.** The upstream [training split table](../../protocols/README.md) includes ASVspoof 2019 LA evaluation audio. The [NII paper, section IV-B](https://arxiv.org/html/2506.21090v4) lists In-the-Wild among corpora excluded from upstream pre-training and post-training. This extension adapts and calibrates on designated speakers from that corpus. Its custom split and duration cap differ from the full-corpus benchmark.

1. Load all 31,779 metadata rows. Strip whitespace from speaker labels. Sort the 54 distinct speaker labels by the SHA-256 of the UTF-8 string `1234:<speaker>`. Assign the first 13 to training, the next 14 to development and the rest to test.
2. Select the first 128 WAV members in ZIP directory order, independently of their labels or detector scores. Keep up to the first 32,000 samples of each 16 kHz mono file. No padding or speech activity filtering. The prefix is a convenience sample.
3. Reject duplicate IDs or paths, speaker overlap, incomplete score joins and class or metadata mismatches. Compare every condition on exactly the same utterance IDs.
4. Use training audio for classifier adaptation only. Choose each threshold on development audio. Use those fixed values across all eight test conditions.

**Channels.** If a floating-point input peak exceeds one, scale the source down once before generating every view. Apply waveform layer normalization independently to each view immediately before inference. Batch only views of one source. The [simulator](channel_simulator.py) preserves sample counts, including odd lengths.

| Condition | Processing before inference | Useful comparison |
|---|---|---|
| `clean` | Original excerpt, with no added distortion | Reference. The recording may already have been compressed. |
| `band8` | Polyphase resampling from 16 to 8 to 16 kHz | Bandwidth change versus original |
| `mulaw`, `alaw` | Same round trip with PCM16 and a G.711 μ-law or A-law encode/decode at 8 kHz | Additional conversion and companding versus `band8` |
| `band8_snr20`, `band8_snr10` | Add white noise after returning to 16 kHz | Added noise versus `band8` |
| `snr20`, `snr10` | Add white noise directly to the original excerpt | Added noise versus original |

Noise power uses whole-clip RMS including pauses, at 20 or 10 dB SNR. Each utterance reuses a seeded noise realization across its four noisy versions. SNR is measured against the corresponding signal before noise. This simulation omits handset responses, packet loss, conversational turn-taking and a real telephone network.

**Operating points.** The score is the real logit minus the fake logit. Scores at or above the cut are accepted as real. On development data, sweep tied scores together. Choose the attainable point with the smallest absolute gap between the two error rates, breaking ties in favor of fewer genuine flags. Put the cut halfway between adjacent scores when possible.

| System | Classifier | Development audio for the cut |
|---|---|---|
| `frozen` | Original NII head | Original |
| `recalibrated` | Same scores as frozen | 8 kHz round trip |
| `clean_head` | Adapted with original training clips | Original |
| `augmented_head` | Adapted with original and 8 kHz views of the same training clips | Original |

[Head adaptation](adaptation.py) fits a 1,024-dimensional linear margin and bias with class-balanced logistic loss plus half the squared distance from the pretrained parameters, including bias. L-BFGS-B starts at the pretrained head. Each class gets half the loss. For the augmented fit each source's weight is split equally across its two views. The two adapted systems each get their own clean-development cut. Their comparison includes the effect of refitting that cut. There is no hyperparameter selection on test audio.

## Read the outputs

The run saves a configuration and protocol digest, manifests, cached logits and embeddings, fitted heads, per-clip scores, thresholds and aggregate tables. Reusing the same command resumes from the cache, checking the actual transformed waveforms. Use a new output directory when changing the configuration, code, model or platform. Keep the data, cache, local score files and fitted parameters outside version control.

| Output under `results/` | Interpretation |
|---|---|
| `<system>/metrics.csv` | Interpolated EER and ROC-AUC describe score ranking. False alarm = genuine flagged fake / all genuine. Miss = fake accepted real / all fakes. Only the latter two use the fixed cut. |
| `<system>/paired.csv` | New errors, corrected errors and net rate changes versus the named audio reference |
| `<system>/by_speaker.csv` | Equal-weight mean across speakers per class and range of pooled rates after removing each speaker in turn |
| `<system>/per_attack.csv` | Miss rates for known attack IDs. In-the-Wild supplies none, so the table has a header only. |
| `systems.csv` | Paired differences between systems at each fixed audio condition |

CSV rates and deltas are fractions. Positive deltas mean more errors. Multiply by 100 for percentage points. Each 95% interval uses 2,000 percentile bootstrap draws of speakers within the relevant class. All paired outcomes for a sampled speaker travel together. The intervals condition on the fitted head and threshold and omit uncertainty in the training and development samples. They are exploratory, with no multiple-comparison adjustment. A missing interval indicates fewer than two speakers or disabled bootstrapping. Zero observed flips can give a zero-width interval even with very little data.

## Optional ASVspoof sensitivity check

Use a CSV from [the upstream converter](../../protocols/ASVspoof2019-LA.py) and the directory represented by `$ROOT` in its paths. The converter has its own dependencies and requires local data. The runner checks the train, development and evaluation ID prefixes and reports known attack IDs. This path was tested with fixtures only. Training overlap rules out a claim of unseen-corpus generalization from these results.

```bash
python -m experiments.telephony.run \
  --asv-csv /path/to/ASVspoof2019-LA.csv --audio-root /path/to/data \
  --checkpoint telephony-assets/model.safetensors --out telephony-runs/asv19
```

## Sources and scope

- NII Yamagishi Laboratory, [Post-training for Deepfake Speech Detection](https://arxiv.org/abs/2506.21090). The [code license](../../LICENSE-CODE) and [checkpoint terms](../../LICENSE-CHECKPOINT) are separate. The checkpoint is distributed under CC BY-NC-SA 4.0.
- Müller et al., [Does Audio Deepfake Detection Generalize?](https://arxiv.org/abs/2203.16263), [In-the-Wild release](https://huggingface.co/datasets/mueller91/In-The-Wild), CC BY-NC 4.0. This study uses short excerpts with simulated channel changes. No recordings, weights, speaker names or embeddings are distributed with the pilot report.
