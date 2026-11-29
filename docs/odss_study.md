# Completed ODSS study

This study used DeepFense to compare audio deepfake detectors on ODSS and to
explore whether strong in-distribution performance transfers to unseen
synthesis systems. Results below are reported from the preserved handover
artifacts, not newly reproduced measurements.

## Selected results

EER is equal error rate; lower is better. These are single-crop test results.

| Model | Test EER | Context |
|-------|---------:|---------|
| Wav2Vec2-base + Nes2Net | 23.99% | Control, resumed to epoch 10 |
| WavLM-base + Nes2Net | 16.38% | 10-epoch candidate |
| WavLM-base + AASIST | 9.61% | Best checkpoint at epoch 7 |
| Wav2Vec2-base + AASIST | 7.38% | Best reported SSL candidate; best checkpoint at epoch 9 |
| Phase-MFCC + SE-ResNet | 0.85% | In-distribution test; both synthesis systems seen in training |
| Phase-MFCC + SE-ResNet | 9.86% | FastPitch/HiFiGAN held out from training and validation |
| Phase-MFCC + SE-ResNet | 17.95% | VITS held out from training and validation |

The best SSL candidate used a frozen `facebook/wav2vec2-base` frontend, an
AASIST backend, and weighted binary cross-entropy. The lower in-distribution
EER of the handcrafted model should not be read as evidence of broad
generalization: its performance degraded on both held-out systems.

## Interpreting the results

- The SSL comparison used one seed. The AASIST and Nes2Net configurations
  also used different learning rates, so their differences cannot be attributed
  to the backend alone.
- The handover's 5%-FAR operating-point calculation selects a threshold from
  spoof scores on the same split being measured. The corresponding genuine
  rejection rate is an **in-sample diagnostic**, not performance at a threshold
  independently selected on validation data. The measured units are clips.
- Source utterance IDs and filenames were checked for overlap between splits.
  That does not establish speaker-disjointness or rule out every kind of
  leakage or dataset-specific shortcut.
- The report and handover are preserved historical artifacts; some of their
  stronger conclusions should be read in light of these qualifications.
  Results from one dataset and seed do not establish deployment reliability.

## Materials and reproducibility

The repository's main checkout is the general DeepFense framework. The later
study used the separate source snapshot under
`DeepFenseODSS_Handover_v2_complete/DeepFenseODSS_Handover_v2/framework/`,
which also contains the phase-MFCC frontend and SE-ResNet backend. It has not
been merged into the main checkout.

The repository root contains `DeepFense_ODSS_Report.pdf`. The handover's
`docs/` directory contains the report source, results summary, experiment
progress and limitations; its `experiments/`, `metadata/`, `runs/`, and
`scripts/` contain study configurations, metadata, recorded results and
drivers. The [repository README](https://github.com/Yaselley/deepfense-framework)
provides direct links to these materials.

The handover does not include ODSS audio or model checkpoints. To reproduce
the later experiments, obtain the audio and required pretrained weights or
checkpoints, adapt the absolute paths in the study configurations, and follow
the handover's reproduction instructions using its framework snapshot.
The [dataset setup guide](dataset_setup_and_running.md) describes data
preparation and train, test and inference commands for the main checkout.
