# Parkinsonian Speech Anomaly Detection Using Deep Learning

An exploratory machine learning research project investigating unsupervised anomaly detection in speech representations using pretrained speech models and reconstruction-based learning.

## Overview

Parkinson's disease can affect speech production, resulting in changes in vocal characteristics such as loudness, pitch stability, articulation, and speech patterns.

This project investigates whether pretrained speech representations can capture patterns in healthy speech and identify deviations associated with Parkinsonian speech.

The primary approach uses a pretrained Wav2Vec2 model to extract speech embeddings, followed by an Autoencoder trained exclusively on healthy speech representations.

Additional experiments investigate Isolation Forest, acoustic characteristics, and anomaly detection thresholds.

**Project Status:** Ongoing Research / Preliminary Experiments

## Research Objectives

- Explore pretrained speech representation models.
- Extract meaningful numerical representations from raw speech recordings.
- Learn healthy speech patterns using unsupervised learning.
- Investigate reconstruction-based anomaly detection.
- Compare Autoencoder performance against Isolation Forest.
- Examine the effects of duplicate recordings on evaluation.
- Investigate anomaly score distributions and threshold selection.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Speech Processing | Librosa |
| Pretrained Models | Hugging Face Transformers |
| Speech Representation | Facebook Wav2Vec2 Base |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Evaluation | ROC-AUC, Bootstrap Confidence Intervals |

## Dataset

The experiments use a local speech dataset organized into two categories:

- Healthy
- Parkinson's

### Initial Dataset Inventory

| Category | Recordings |
|---|---:|
| Healthy | 574 |
| Parkinson's | 560 |
| Total | 1,134 |

### Audio Characteristics

Initial audio inspection established:

- Audio format: WAV
- Original sampling frequency: 8,000 Hz
- Audio converted to mono during loading.
- Healthy recording duration: 1.48–5.76 seconds.
- Average healthy recording duration: 3.03 seconds.
- Average Parkinson's recording duration: 3.54 seconds.

The dataset was also examined for duplicate recordings using SHA-256 file hashes.

### Deduplication Results

| Category | Initial recordings | Unique recordings |
|---|---:|---:|
| Healthy | 574 | 287 |
| Parkinson's | 560 | 280 |
| Total | 1,134 | 567 |

Duplicate recordings were identified and excluded from the subsequent clean evaluation.

**Dataset provenance and participant-level metadata are still being verified.** Consequently, the current evaluation should not be interpreted as subject-independent validation.

## Methodology

### 1. Audio Preprocessing

Raw WAV recordings are loaded using Librosa.

The preprocessing workflow includes:

- Audio loading.
- Mono conversion.
- Sampling-rate inspection.
- Resampling from 8 kHz to 16 kHz.
- Waveform visualization.
- Recording duration analysis.

### 2. Speech Embedding Extraction

The pretrained `facebook/wav2vec2-base` model is used to extract speech representations.

Each audio recording is passed through the pretrained model.

The resulting frame-level representations are mean-pooled across the time dimension.

This produces a fixed-size embedding:

**768-dimensional speech representation per recording.**

The extracted embeddings are checked for missing and infinite values.

### 3. Healthy-Only Autoencoder

A feed-forward Autoencoder is implemented using PyTorch.

Architecture:

Input (768) → 256 → 64 → 32 → 64 → 256 → Output (768)

The encoder compresses the speech representation into a 32-dimensional latent representation.

The decoder attempts to reconstruct the original embedding.

The model is trained using healthy speech embeddings only.

**Training configuration:**

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Squared Error
- Epochs: 50
- Batch size: 32

Reconstruction error is calculated for each recording.

Higher reconstruction errors indicate greater deviation from the learned healthy-speech representation patterns.

### 4. Isolation Forest Baseline

Isolation Forest is implemented as an additional anomaly detection approach.

The model is fitted using healthy training embeddings.

Anomaly scores are calculated for healthy validation and Parkinson's evaluation recordings.

The results are compared against the Autoencoder approach.

### 5. Duplicate-Aware Evaluation

The initial experiments were followed by a deduplication procedure.

The clean evaluation uses:

| Split | Recordings |
|---|---:|
| Healthy training | 229 |
| Healthy validation | 58 |
| Parkinson's evaluation | 280 |

An 80/20 split is applied to the unique healthy recordings.

StandardScaler is fitted exclusively on healthy training embeddings and subsequently applied to the validation and evaluation sets.

### 6. Evaluation Metrics

The experiments investigate:

- ROC-AUC
- Reconstruction error distributions
- Precision
- Recall
- F1-score
- Confusion matrix
- Threshold sensitivity
- Bootstrap confidence intervals

Thresholds are derived from healthy validation reconstruction errors.

## Preliminary Results

### Autoencoder

Following duplicate removal:

| Metric | Result |
|---|---:|
| Healthy validation recordings | 58 |
| Parkinson's evaluation recordings | 280 |
| Healthy mean reconstruction error | 0.220436 |
| Parkinson's mean reconstruction error | 0.527502 |
| ROC-AUC | 0.8822 |
| 95th percentile threshold | 0.516441 |
| Bootstrap iterations | 2,000 |
| Bootstrap 95% confidence interval | 0.8204–0.9385 |

### Isolation Forest

| Metric | Result |
|---|---:|
| ROC-AUC | 0.5586 |

### Model Comparison

The preliminary results indicate stronger recording-level separation using the Wav2Vec2 + Autoencoder approach than the Isolation Forest baseline.

However, these findings require further investigation, particularly through participant-independent validation and improved dataset verification.

## Repository Structure

```text
Parkinsonian-Speech-Anomaly-Detection/
│
├── Parkinsonian_Speech_Research.ipynb
│
├── research_results/
│   ├── baseline_comparison.csv
│   ├── bootstrap_auc_results.csv
│   ├── deduplicated_threshold_analysis.csv
│   └── research_summary.csv
│
├── Voice_Dataset/
│   ├── Healthy/
│   └── Parkinsons/
│
└── README.md
```

The dataset and generated research outputs may be maintained locally rather than committed to GitHub.

## Current Limitations

- Dataset provenance requires further verification.
- Participant IDs and recording-level metadata are not yet established.
- Current evaluation is recording-level, not subject-wise.
- The current results are preliminary and do not establish clinical diagnostic performance.
- The effect of recording duration and other confounding acoustic characteristics requires further investigation.
- Generalization to unseen participants remains to be evaluated.

## Future Work

1. Verify the dataset source and participant metadata.
2. Implement subject-wise train/validation/test splitting.
3. Investigate additional pretrained speech models such as HuBERT and WavLM.
4. Compare different speech representation layers.
5. Investigate traditional acoustic features, including MFCCs, jitter, shimmer, and pitch.
6. Explore Mahalanobis Distance as an additional anomaly detection baseline.
7. Improve anomaly score calibration and threshold selection.
8. Conduct more rigorous evaluation using participant-independent experiments.

## Disclaimer

This is an exploratory machine learning research project. The anomaly scores are experimental outputs and are not intended for medical diagnosis or clinical decision-making.
