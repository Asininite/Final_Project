# Software Requirements Specification (SRS)

Project: Adversarial Deepfake Detector (prototype)
Location: d:/FINAL_PROJECT
Date: 2025-10-23
Author: (updated)

## 1. Purpose
This document specifies the functional and non-functional requirements for the Adversarial Deepfake Detector prototype. The system detects whether an input face image/frame is a deepfake and evaluates robustness to adversarial perturbations (FGSM, PGD, C&W). The repository contains preprocessing tools, dataset loaders, a small baseline model and pretrained-backbone options, attack implementations, training/evaluation scripts, and a minimal FastAPI inference server. The SRS is intended for developers, testers, and researchers who will extend or use the project.

## 2. Scope
The prototype is a research/engineering codebase intended for:
- Rapid experimentation with detectors for deepfakes and adversarial attacks.
- Smoke testing and reproducible small-scale experiments using synthetic and frame-level datasets.

It is not a production-grade detector (no hardened deployment, no privacy guarantees). The project contains preprocessing tools, dataset loaders, small and pretrained model options, attack implementations, and training/evaluation scripts.

## 3. Stakeholders
- Researchers developing and evaluating adversarial robustness for deepfake detection.
- Engineers who will integrate real datasets (FF++, Celeb-DF, DFDC).
- Students learning adversarial ML techniques.

## 4. Definitions and Acronyms
- FF++: FaceForensics++ dataset
- FGSM: Fast Gradient Sign Method
- PGD: Projected Gradient Descent
- C&W: Carlini-Wagner attack
- SRS: Software Requirements Specification
- SDD: Software Design Document

## 5. System Overview
The system has these logical components:
- Preprocessing: frame extraction and face cropping (`tools/face_preprocess.py`).
- Datasets: synthetic dataset (`datasets.py`) and real-frame dataset loader (`datasets/ffpp_dataset.py`).
- Models: `SmallCNN` (lightweight), option to swap pretrained backbones (ResNet50/MobileNetV3).
- Attacks: FGSM, PGD, C&W (L2 Carlini–Wagner implemented in `attacks.py` for evaluation).
- Training and evaluation: `train.py` orchestrates training, validation, and robustness evaluation.
- Utilities and docs: helpers and markdown instructions.

## 6. Functional Requirements (FR)
FR-1: Data ingestion
- The system shall accept pre-extracted frames or crops via a CSV catalog containing rows (path,label,video).
- The system shall accept synthetic data (for smoke tests) without external dependencies.

FR-2: Preprocessing
- The system shall extract frames from videos using `ffmpeg` and detect faces using MTCNN (if available) and save cropped images with labels.

FR-3: Model training
- The system shall train a model (SmallCNN or chosen backbone) on labeled images using cross-entropy loss.
- The system shall support configurable hyperparameters: learning rate, batch size, epochs, and optimizer.

FR-4: Adversarial attack generation
- The system shall generate adversarial examples using FGSM, PGD, and C&W (L2) for evaluation. C&W is implemented in `attacks.py` and intended primarily for evaluation as it is slower than FGSM/PGD.

FR-5: Adversarial evaluation
- The system shall evaluate model performance on clean and adversarially perturbed validation sets and report loss and accuracy.

FR-6: Extensibility
- The system shall allow swapping the backbone model to pretrained ResNet50 or MobileNetV3 (small/large) and toggling freezing/unfreezing layers. A `backbones.py` factory provides model selection and correct ImageNet preprocessing transforms.

FR-8: Checkpointing and resume
- The system shall save model checkpoints (model state_dict, optimizer state, scheduler state, epoch, RNG seeds) to disk at configurable intervals and when validation improves. Checkpoints are saved to the directory provided by `--save-dir` and include both `best.pth` and `last.pth` semantics.
- The system shall provide a mechanism to resume training from a checkpoint and continue training/evaluation. `--resume /path/to/checkpoint.pth` restores model and optimizer states and RNG seeds when possible.

FR-9: Adversarial training
- The system shall support adversarial training using FGSM and PGD (configurable eps, alpha, iterations) as a training mode option. The mode shall be selectable via CLI (`--adv-train {none,fgsm,pgd}`) and expose hyperparameters (`--eps`, `--pgd-steps`, `--pgd-alpha`).

FR-10: Backbone selection
- The system shall support selecting backbone models (e.g., `smallcnn`, `resnet50`, `mobilenet_v3_large`, `mobilenet_v3_small`) via CLI flags and automatically apply the appropriate preprocessing transforms (ImageNet mean/std for pretrained backbones). `--pretrained` toggles ImageNet weights when available; `--freeze-backbone` freezes backbone parameters.

FR-7: CLI and configuration
- The system provides `train.py` with CLI flags for epochs, batch-size, backbone selection, dataset CSV path, pretrained/freeze flags, adversarial training/evaluation modes, checkpointing (`--save-dir`, `--resume`), and deterministic seeding. The CLI serves as the primary configuration interface.

## 7. Non-functional Requirements (NFR)
NFR-1: Usability
- Developers should be able to run a smoke test in under a few minutes on a modern laptop (synthetic data mode or a very small subset of FF++ frames).

NFR-2: Reproducibility
- Experiments shall document important hyperparameters; code should allow quick smoke tests to confirm reproducibility.

NFR-3: Performance
- The prototype should be efficient enough to run small experiments; full-scale training times are expected to be high and depend on hardware.

NFR-4: Security and privacy
- The prototype will not collect or exfiltrate user data. When working with face datasets, users must follow dataset licensing and privacy rules off-repository.

NFR-5: Maintainability
- Code should be modular (datasets, models, attacks) to ease extension.

## 8. Data Requirements
- Image tensors: shape (C,H,W), float32, normalized to [0,1] or ImageNet mean/std if using pretrained models.
- Catalog CSV schema: columns `path,label,video` where `label` ∈ {0,1}.
- Model checkpoint: PyTorch `state_dict` (binary).

## 9. Interfaces
- Command-line interface: `train.py` parameters.
- Filesystem: dataset csv and image files; output directories for checkpoints and logs.

## 10. Acceptance Criteria
- A developer can run a synthetic smoke test:`python train.py --epochs 1 --batch-size 32 --smoke` and observe training and evaluation output without runtime errors.
- `datasets/ffpp_dataset.py` must load `catalog.csv` and return `(img_tensor, label)` pairs for real frames.
- `tools/face_preprocess.py` must extract frames and create `catalog.csv` for small test videos when `ffmpeg` is available.
- FGSM, PGD, and C&W attacks must produce perturbed images with a measurable drop in detection accuracy on a trained model during evaluation.
- The training script shall be able to save and load checkpoints. Example: `--save-dir` argument saves `best.pth` and `last.pth`; `--resume /path/to/checkpoint.pth` resumes training when compatible.
- The training script shall be able to run adversarial training: e.g. `--adv-train pgd --eps 8/255 --pgd-steps 7` successfully runs and produces a model file.
- The training script shall accept `--backbone mobilenet_v3_large` or `--backbone resnet50` with `--pretrained` to use ImageNet weights and apply ImageNet preprocessing.

## 11. Constraints and Assumptions
- Assumes `ffmpeg` is available on PATH for preprocessing.
- Assumes PyTorch and torchvision are installed in the environment.
- The prototype is not intended for adversarial robustness certification.

## 12. Risks
- Running attacks and adversarial training can be computationally expensive.
- Using real face datasets may impose licensing and privacy constraints.

## 13. Appendix (commands)
- Run synthetic smoke test:
```powershell
python train.py --epochs 1 --batch-size 32 --smoke
```
- Train on a small FF++ catalog (assumes `catalog.csv` exists):
```powershell
python train.py --dataset-csv .\data\ffpp_small\catalog.csv --backbone resnet50 --pretrained --epochs 2 --save-dir .\artifacts
```
- Adversarial training example (PGD):
```powershell
python train.py --dataset-csv .\data\ffpp_small\catalog.csv --backbone resnet50 --pretrained --adv-train pgd --eps 8/255 --pgd-steps 7 --pgd-alpha 2/255 --epochs 2 --save-dir .\artifacts
```
- Run FastAPI server for inference (optional):
```powershell
uvicorn server:app --reload --port 8000
```


----

(End of SRS)
