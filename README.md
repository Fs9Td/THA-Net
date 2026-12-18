# THA-Net: Motion-Aligned Sparse Trace Recovery with Persistence-Gated Decoding for Long-Window Event Stream Segmentation (IEEE TCSVT 2026)

[Paper](https://ieeexplore.ieee.org/document/11737647) · [Pretrained weights](checkpoints/best.pth) · [Configuration](configs/THA-Net.yaml)

THA-Net recovers the motion traces of tiny UAVs in long event streams. It aggregates sparse features along candidate trajectories and uses a persistence gate to suppress background activity that repeatedly triggers events at the same location.

## Installation

We tested THA-Net on Linux with Python 3.8, PyTorch 1.9.1+cu111, spconv-cu113 2.3.6 and an NVIDIA RTX 3090.

```bash
conda create -n tha-net python=3.8
conda activate tha-net
python -m pip install -r requirements.txt
```

## Dataset

Download [EV-UAV](https://github.com/ChenYichen9527/EV-UAV) and keep the official splits and original `.npz` files. Set `EV_UAV_ROOT` to the directory containing all three splits.

```bash
export EV_UAV_ROOT=/path/to/EV-UAV
```

```text
EV-UAV/
├── train/   # 99 sequences
├── val/     # 24 sequences
└── test/    # 24 sequences
```

## Training

The default configuration in `configs/THA-Net.yaml` trains the model for 50 epochs. The training script saves the checkpoint with the highest validation IoU to `outputs/best.pth`.

### Single GPU

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --data-root "$EV_UAV_ROOT"
```

### Two GPUs

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
  --nproc_per_node=2 --use_env train.py --data-root "$EV_UAV_ROOT"
```

## Evaluation

### Single GPU

The evaluation script loads `checkpoints/best.pth` by default. To evaluate your own model, add `--checkpoint outputs/best.pth`.

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py --data-root "$EV_UAV_ROOT"
```

### Multiple GPUs

This example uses two GPUs. To use more, list the device IDs in `CUDA_VISIBLE_DEVICES` and set `--nproc_per_node` to the number of GPUs.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run \
  --nproc_per_node=2 eval.py --data-root "$EV_UAV_ROOT" --split test \
  --output outputs/test_metrics.json
```

Each GPU processes a distinct set of complete sequences. The processes sum the raw counts across GPUs, then the main process reports the metrics and writes the JSON file. For validation, use `--split val` and choose a separate output file.

### Metrics

Validation and testing retain every event. We use a foreground probability threshold of 0.9 and compute IoU and target-event accuracy (ACC) from counts pooled over the entire split.

For detection probability (Pd) and false alarm rate (Fa), we follow the [EV-UAV evaluation code](https://github.com/ChenYichen9527/EV-UAV/blob/main/utils/eval.py). We use 50 ms time slices and an instance coverage threshold of 0.0001. Each 8-connected component of false positives in a slice counts as one false alarm. See [utils/metrics.py](utils/metrics.py) for the implementation.

## EV-UAV Test Results

To improve model performance, we optimized the implementation and training strategy. The table below reports the results of the optimized model on the EV-UAV test set.

| Model | IoU (%) ↑ | ACC (%) ↑ | Pd (%) ↑ | Fa (×10⁻⁴) ↓ |
|---|---:|---:|---:|---:|
| THA-Net | 89.32 | 96.46 | 95.07 | 0.0779 |

## Citation

```bibtex
@article{zhang2026thanet,
  author = {Mingjin Zhang and Shuaipeng Fan and Jie Guo and Yunsong Li},
  title = {{THA-Net}: Motion-Aligned Sparse Trace Recovery with Persistence-Gated Decoding for Long-Window Event Stream Segmentation},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year = {2026},
  doi = {10.1109/TCSVT.2026.3743401}
}
```

## Acknowledgements

We thank the authors of [EV-UAV and EV-SpSegNet](https://github.com/ChenYichen9527/EV-UAV) for releasing the dataset and baseline code.

## Related Work

[RidgeField-Net](https://github.com/Fs9Td/RidgeField-Net) (ACM MM 2026)
