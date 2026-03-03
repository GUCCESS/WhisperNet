# WhisperNet (CVPR26)
WhisperNet: A Scalable Solution for Bandwidth-Efficient Collaboration

![WhisperNet_Overview](https://github.com/GUCCESS/WhisperNet/blob/main/image.png)

> [**WhisperNet: A Scalable Solution for Bandwidth-Efficient Collaboration**](https://arxiv.org/abs/2603.01708),  

> Gong Chen¹, Chackun Zhang²*, Xinyan Zhao²  

> ¹School of Computer Science and Technology, Tianjin University  

> ²School of Cybersecurity, Tianjin University  

> Accepted by CVPR 2026

### Abstract

Collaborative perception is vital for autonomous driving yet remains constrained by tight communication budgets. Earlier work reduced bandwidth by compressing full feature maps with fixed-rate encoders, which adapts poorly to a changing environment, and it further evolved into spatial selection methods that improve efficiency by focusing on salient regions, but this object-centric approach often sacrifices global context, weakening holistic scene understanding. To overcome these limitations, we introduce WhisperNet, a bandwidth-aware framework that proposes a novel, receiver-centric paradigm for global coordination across agents. Senders generate lightweight saliency metadata, while the receiver formulates a global request plan that dynamically budgets feature contributions across agents and features, retrieving only the most informative features. A collaborative feature routing module then aligns related messages before fusion to ensure structural consistency. Extensive experiments show that WhisperNet achieves state-of-the-art performance, improving AP@0.7 on OPV2V by 2.4% with only 0.5% of the communication cost. As a plug-and-play component, it boosts strong baselines with merely 5% of full bandwidth while maintaining robustness under localization noise. These results demonstrate that globally-coordinated allocation across what and where to share is the key to achieving efficient collaborative perception.

### Installation

```bash

# Setup conda environment

conda create -n whispernet python=3.7 -y

conda activate whispernet

# Install PyTorch 1.9.1 (CUDA 11.1 version)

pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \

    -f https://download.pytorch.org/whl/torch_stable.html

# Install spconv (choose the correct cuda version for your system)

pip install spconv-cu113

# Install dependencies

pip install -r requirements.txt

# Build cuda extensions for bounding box NMS

python opencood/utils/setup.py build_ext --inplace

# Install OpenCOOD in development mode

python setup.py develop
```

### Quick Start

#### Train

Make sure the `root_dir` in the config file (e.g. `opencood/hypes_yaml/whispernet.yaml`) points to your training dataset (e.g. `opv2v/train`).

```bash
python opencood/tools/train.py --hypes_yaml ${CONFIG_FILE} [--model_dir ${CHECKPOINT_FOLDER}]
```

- `hypes_yaml`: path to the yaml config (e.g. whispernet version)
- `model_dir` (optional): path to existing checkpoint folder for fine-tuning

#### Test / Inference

Ensure `validation_dir` in `config.yaml` points to your test set (e.g. `opv2v/test`).

```bash
python opencood/tools/inference.py --model_dir ${CHECKPOINT_FOLDER}
```

### Citation

If you find WhisperNet helpful in your research, please consider citing:

```bibtex
@misc{chen2026whispernetscalablesolutionbandwidthefficient,
      title={WhisperNet: A Scalable Solution for Bandwidth-Efficient Collaboration}, 
      author={Gong Chen and Chaokun Zhang and Xinyan Zhao},
      year={2026},
      eprint={2603.01708},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.01708}, 
}
```

### Acknowledgment

We sincerely thank the authors of the following high-quality open-source projects and datasets:

- [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD)
- [Where2comm](https://github.com/MediaBrain-SJTU/Where2comm)
