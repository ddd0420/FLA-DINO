FLA-DINO: Frequency-Guided Lightweight Adaptation of DINOv3 for Gastric Histopathological Image Segmentation




## Installation
Clone the DINOv3 repository:
```bash
git clone https://github.com/facebookresearch/dinov3.git
```

The reference runs used Python 3.11.11, PyTorch 2.12.1+cu126, torchvision 0.27.1+cu126 and an RTX 4090. 

Install the main packages:
```bash
pip install requirements.txt
```

<!-- ## Config

All experiment settings live in `config.yaml`.

- Edit dataset paths, checkpoints, and model defaults there. -->


## Run
Train:
```bash
export DINO_EXPERIMENT="gastric_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="seed_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="gcss_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="gcps_lite_lora_full"
python train_lite.py
export DINO_EXPERIMENT="glas_lite_lora_full"
python train_lite.py
```

Test:
```bash
export DINO_EXPERIMENT="gastric_lite_lora_full_test"
python test.py
export DINO_EXPERIMENT="seed_lite_lora_full_test"
python test.py
export DINO_EXPERIMENT="gcss_lite_lora_full_test"
python test.py
export DINO_EXPERIMENT="gcps_lite_lora_full_test"
python test.py
export DINO_EXPERIMENT="glas_lite_lora_full_test"
python test.py
```
