# Semantic-Bottleneck-FAD

Official implementation of **"Prompt-Conditioned Semantic Bottleneck for Cross-Domain Face Attack Detection"**, accepted by **NeurIPS 2026**.

This repository provides the training and evaluation code for prompt-conditioned semantic bottleneck learning for cross-domain face attack detection (FAD).

<img width="1903" height="834" alt="framework1106" src="https://github.com/user-attachments/assets/f08ed796-ce19-490c-ad8a-96349dd2a5bc" />

## Repository Structure

```text
Semantic-Bottleneck-FAD/
├── README.md
├── config.py           # Experiment configuration
├── train_ffd.py        # Training and evaluation entry point
├── optimizer.py        # Optimizer construction
├── lr_scheduler.py     # Learning-rate scheduler
├── performance.py      # AUC / ACC / HTER evaluation utilities
└── utils_st.py         # Checkpoint and distributed-training utilities
```


## Requirements

The visible implementation uses Python and PyTorch, together with the following packages:

- Python 3
- PyTorch
- torchvision
- [timm](https://github.com/huggingface/pytorch-image-models)
- NumPy
- scikit-learn
- PyYAML
- yacs

Install the Python dependencies in your environment. For example:

```bash
pip install torch torchvision timm numpy scikit-learn pyyaml yacs
```

Choose a PyTorch/CUDA combination compatible with your GPU driver and environment. For reproducibility, we recommend recording the exact package versions and CUDA version used in your experiments.

## Data Preparation

The data pipeline is provided through the project-specific `data` package imported by `train_ffd.py`. The training loader is expected to return batches containing:

- face-frame tensors;
- binary real/fake labels;
- precomputed semantic teacher features.

The training loop consumes batches in the following form:

```python
(samples, targets, semantic_token)
```

The validation loader supplies batches in the following form:

```python
(samples, targets)
```

Semantic teacher features should be extracted in advance using the frozen vision-language teacher and the prompt design described in the paper. During student training, these features are treated as fixed supervision targets.

The default configuration in `config.py` exposes the following data options:

| Option | Description |
|---|---|
| `DATA.DATA_PATH` | Dataset root directory |
| `DATA.DATASET` | Dataset identifier |
| `DATA.BATCH_SIZE` | Batch size per GPU |
| `DATA.FRAME_LEN` | Number of frames sampled per video |
| `DATA.IMG_SIZE` | Input image size |

The exact dataset directory layout, annotation format, frame sampling strategy, and semantic-feature storage format depend on the corresponding `data` package implementation.

## Training

The training and evaluation entry point is `train_ffd.py`. It requires an experiment YAML configuration file and the project-specific data, model, and logger components described above.

A command template is:

```bash
python train_ffd.py \
    --cfg path/to/your_config.yaml \
    --batch_size 48 \
    --frame_len 2 \
    --output output \
```

Important command-line arguments:

| Argument | Description |
|---|---|
| `--cfg` | Path to the experiment YAML configuration |
| `--data_path` | Dataset root directory |
| `--batch_size` | Batch size per GPU |
| `--frame_len` | Number of frames sampled per video |
| `--output` | Root directory for experiment outputs |
| `--sem_w` | Semantic-loss weight option |
| `--eval` | Enable evaluation-only mode |

Configuration defaults are defined in `config.py`. Values can be set in the YAML file and overridden using command-line arguments.

## Evaluation

To evaluate a trained checkpoint, provide the checkpoint path and enable evaluation mode:

```bash
python train_ffd.py \
    --cfg path/to/your_config.yaml \
    --data_path /path/to/your/evaluation_data \
    --resume /path/to/checkpoint.pth \
    --eval
```

The validation code supports frame-level predictions and computes video-level scores by averaging the predicted positive-class probabilities across frames in each video.

The reported metrics include:

- **AUC**: Area Under the ROC Curve.
- **ACC**: Classification accuracy.
- **HTER**: Half Total Error Rate.

The current validation routine writes score files (for example, `ocim_score.txt`) to the working directory.

## Implementation Notes

- The released training script uses CUDA for model execution.
- The pre-trained ViT-B/16 checkpoint `vit.bin` is loaded locally.
- Semantic teacher features are expected to be precomputed and supplied by the data loader.

## Citation

If you find this work useful, please cite the paper:

```text
Prompt-Conditioned Semantic Bottleneck for Cross-Domain Face Attack Detection.
Advances in Neural Information Processing Systems (NeurIPS), 2026.
```

The final BibTeX entry, DOI, and page range can be added after the official proceedings metadata becomes available.

