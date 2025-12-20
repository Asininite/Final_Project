# Software Design Document (SDD) — AFSL Deepfake Detection (high level)

Date: 2025-10-23

1. Purpose
This document describes the high-level system design for a deepfake detection system that uses Adversarial Feature Similarity Learning (AFSL) as its robustness-enhancing component. The SDD is implementation-agnostic and focuses on system components, data flow, algorithmic responsibilities, interfaces, and non-functional requirements required to meet the WHAT-only project guidelines.

2. System overview
The system's goal is to detect manipulated facial media (deepfakes) and improve robustness against adversarial perturbations by training models to preserve discriminative feature relationships (AFSL). The system supports: training detectors with AFSL, evaluating robustness under standard attacks (FGSM, PGD, C&W), a privacy-shield demonstration, and small-scale experiments on frame-level deepfake datasets.

3. Key components (conceptual)
- Detector model: a deep neural network producing per-image predictions (real/fake) and feature embeddings used by AFSL.
- AFSL objective: a training objective that enforces similarity constraints between clean and adversarial feature representations while preserving discrimination between classes.
- Adversarial attack suite: algorithms to generate targeted and untargeted perturbations for evaluation and training.
- Dataset & split manager: ensures correct dataset splits (no leakage) and metadata tracking for experiments.
- Evaluation & metrics: computes clean accuracy, ROC AUC, robust accuracy at fixed budgets, attack success rates, and feature-similarity diagnostics.
- Demo modules: routines to show adversarial effect and privacy shield results for short, reproducible examples.

4. Data flow (conceptual)
1) Dataset ingestion: image frames and labels are provided and split into disjoint partitions for training, validation, and test.
2) Training loop: batches from the training partition feed the detector to compute classification loss and AFSL loss (combined as the optimization target).
3) Adversarial generation: for evaluation (and optionally training), adversarial examples are generated and fed back into the detector to compute robust metrics and AFSL diagnostics.
4) Reporting: metrics and model checkpoints are recorded with experiment metadata for reproducibility.

5. Algorithmic responsibilities (high level)
- AFSL objective: define and weight the AFSL term relative to classification loss, specify the feature similarity or distance used (e.g., L2 distance in feature space or cosine similarity), and outline expected behavior (closer features between clean and perturbed images of same class, increased margin between classes).
- Attack definitions: describe the attacker goals and threat model (white-box untargeted attacks for FGSM/PGD, stronger L2 targeted attack for C&W) and the evaluation budgets.
- Evaluation protocol: specify how robust accuracy is computed (per-attack budgets, per-sample success measures), statistical reporting (mean, std across runs), and dataset split rules.

6. Interfaces and contracts
- Detector interface: accepts batches of images and returns logits/probabilities and feature embeddings for AFSL.
- AFSL interface: accepts pairs/triplets of features (clean, perturbed, negatives) and returns a scalar loss to combine with classification loss.
- Attack interface: accepts model and inputs and returns perturbed inputs and optional diagnostic info (perturbation norms, iterations).
- Evaluation interface: accepts a model and dataset split and produces standardized metrics and a human-readable summary.

7. Non-functional requirements
- Reproducibility: experiments must record seeds, hyperparameters, and model checkpoints.
- Efficiency: AFSL and attack evaluation should be designed so a small demo can run on a single GPU or CPU for smoke tests.
- Maintainability: the system should separate concerns (model, loss, attacks, evaluation) so components can be swapped or upgraded.
- Ethics & safety: the system must include documentation on intended use, limitations, dataset licensing, and privacy considerations for the privacy-shield demo.

8. Acceptance criteria (high-level)
- AFSL improves at least one robustness metric vs. a baseline in a reproducible small-scale experiment.
- Adversarial demo clearly shows performance degradation on attacked inputs for a pretrained backbone.
- Privacy shield demo demonstrates reduced recognizability while maintaining human-perceived similarity.
- Small-scale FF++ experiment runs end-to-end and reports the required metrics.

9. Risk and mitigation (concise)
- Risk: AFSL may not generalize across datasets — mitigate by testing on multiple small subsets and reporting limitations.
- Risk: C&W evaluation can be slow — mitigate by limiting iterations for demo runs and documenting full settings for reproduction.
- Risk: misuse of privacy shield — mitigate with clear ethics guidance and intended-use restrictions.

10. Future considerations (non-exhaustive)
- Expand to larger datasets and distributed training for publication-scale experiments.
- Add interpretability analyses for AFSL feature alignment and failure cases.

End of SDD (high level)
