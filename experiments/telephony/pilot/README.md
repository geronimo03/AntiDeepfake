# Which changes caused missed fakes?

**The same four fake clips from four speakers passed the detector at 10 dB SNR with and without 8 kHz resampling.** The frozen detector caught all 27 fakes in the original excerpts, after resampling alone and after either G.711 conversion. In this pilot, adding white noise caused the observed misses. A larger sample and more noise types are needed to assess how often that pattern recurs.

[One-page PDF](AntiDeepfake-pilot.pdf) · [Reproduce the pilot](../README.md) · [Run configuration](run.json) · [Thresholds](thresholds.json) · [System comparisons](results/systems.csv)

## Frozen MMS-300M detector

The cut was 0.936629 in real-minus-fake logit units, selected on the original development excerpts. Each row uses the same 45 genuine and 27 fake test recordings. A false alarm flags a genuine recording. A miss accepts a fake. The EER and ROC-AUC columns describe ranking across thresholds.

| Audio | False alarms | Misses | EER | ROC-AUC |
|---|---:|---:|---:|---:|
| Original excerpt | 4/45 | 0/27 | 3.70% | 0.9967 |
| 8 kHz round trip | 1/45 | 0/27 | 2.22% | 0.9951 |
| 8 kHz + G.711 μ-law | 1/45 | 0/27 | 2.22% | 0.9975 |
| 8 kHz + G.711 A-law | 1/45 | 0/27 | 2.22% | 0.9942 |
| 8 kHz + noise at 20 dB SNR | 6/45 | 1/27 | 6.67% | 0.9885 |
| 8 kHz + noise at 10 dB SNR | 3/45 | 4/27 | 8.89% | 0.9687 |
| 16 kHz + noise at 20 dB SNR | 5/45 | 1/27 | 6.67% | 0.9901 |
| 16 kHz + noise at 10 dB SNR | 3/45 | 4/27 | 8.89% | 0.9630 |

![Paired error changes from the original excerpts for the frozen detector](results/frozen/changes.svg)

- **Bandwidth.** The round trip corrected three false alarms across two speakers and created no new errors. The false alarm rate fell from 8.9% to 2.2%. The paired change was −6.7 percentage points, with a 95% speaker-bootstrap interval of −13.5 to 0.0. That interval reaches zero. The data give little reason to expect a reliable benefit from downsampling.
- **Codecs.** Neither G.711 variant changed a decision relative to the bandwidth control. A zero count in 72 trials cannot establish robustness to real telephone networks.
- **Noise.** At 10 dB SNR, the miss rate rose by 14.8 points relative to the original excerpts, with a 95% interval of +5.4 to +28.6. Leaving out one test speaker at a time gave miss rates of 11.5% to 17.6%. The two bandwidths use the same seeded noise per source, so these are paired observations of four failures.

[Unrounded metrics](results/frozen/metrics.csv) · [New and corrected errors](results/frozen/paired.csv) · [Speaker sensitivity](results/frozen/by_speaker.csv)

## Did changing the classifier help?

**No benefit appeared at the selected thresholds.** Both [clean-only adaptation](results/clean_head/metrics.csv) and [augmented adaptation](results/augmented_head/metrics.csv) produced the same binary decisions as the frozen detector on all 576 test views. Only 14 training clips were available for a regularized fit of 1,025 parameters. A null result here says little about augmentation with more data.

[Recalibration](results/recalibrated/metrics.csv) raised the cut to 1.146253. It added a false alarm on one clip in the 8 kHz / 10 dB condition and one in the 16 kHz / 20 dB condition, without preventing any misses.

## Sample and limitations

| Split | Speakers | Genuine | Fake | Role |
|---|---:|---:|---:|---|
| Training | 6 | 9 | 5 | Adapt linear head only |
| Development | 8 | 31 | 11 | Pick operating points |
| Test | 19 | 45 | 27 | Evaluate all conditions |

The 128 recordings are an archive-order convenience sample from [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild). The experiment used up to the first two seconds of each recording. That cap shortened 106 clips. The three splits have disjoint speaker labels. One speaker contributed 17 of the 45 genuine test clips and another contributed 10 of the 27 fake clips. Uncertainty estimates condition on the fitted heads and thresholds. The four conditions with noise share a single noise draw per recording. These results describe short English excerpts with simulated distortions. They cannot establish performance on real calls, Korean speech or other generators.

**Next experiment.** Freeze this detector and cut. On new recordings from held-out speakers, repeat the paired 10 dB comparison with several noise draws per clip and with recorded background noise. Report how often each spoof crosses the cut across draws. Keep all draws for a source together when estimating uncertainty. This separates consistently vulnerable clips from an unlucky noise realization.

## Verification and attribution

OpenAI Codex implemented and ran this pilot on CPU using NII's pretrained checkpoint. The run used cached features after checking the input views. A separate calculation using scikit-learn ROC curves and direct error counts agreed for all 32 system-by-condition rows. A second pass over the cache reproduced the aggregate CSVs byte for byte. After running the [reproduction commands](../README.md), check the metrics and paired outcomes locally.

```bash
python experiments/telephony/pilot/verify.py telephony-runs/pilot
```

The [guided notebook](../Missed-deepfakes-lab.ipynb) includes per-clip scores for the 27 fakes and shows how to repeat the noise experiment. [Model and dataset credits](../README.md#sources-and-scope)
