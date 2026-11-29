# GenHOI

PyTorch implementation of [**GenHOI: Generalized Hand-Object Pose Estimation with Occlusion Awareness**](https://arxiv.org/abs/2603.19013), with training and evaluation on DexYCB and HO3Dv2.

[arXiv](https://arxiv.org/abs/2603.19013) · [Pretrained models](https://huggingface.co/biubiu0613/GenHOI) · [Text and annotations](https://huggingface.co/datasets/biubiu0613/GenHOI-data)

## 1. Installation

Tested with Linux, Python 3.9, PyTorch 2.1.0 and CUDA 11.8.

```bash
git clone https://github.com/huiyang0613/GenHOI.git
cd GenHOI
conda create -n genhoi python=3.9 -y
conda activate genhoi
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install huggingface_hub==0.36.2
```

For HO3D, also download the DINOv2 source:

```bash
git clone https://github.com/facebookresearch/dinov2.git external/dinov2
```

## 2. Data preparation

### Datasets and dependencies

Download the following assets and set their paths in the configuration files.

| Asset | Download / preparation |
| --- | --- |
| DexYCB | [Official website](https://dex-ycb.github.io/). Download all ten subjects, calibration and models. |
| HO3D | [HO3Dv2 download](https://1drv.ms/f/c/11742dd40d1cbdc1/ElPb2rhOCeRMg-dFSM3iwO8B5nS1SgnQJs9F6l28G0pKKg?e=TMuxgr), following the [official instructions](https://github.com/shreyashampali/ho3d). Use **v2**, with `.png` RGB images. |
| MANO | Obtain `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` from [MANO](https://mano.is.tue.mpg.de/) and place them in `tool/mano_models/`. |
| YCB models | Use the canonical `points.xyz` models from DexYCB and `simple_ycb_models.zip` from [HOISDF](https://zenodo.org/records/11668766). |
| SDF and HO3D masks | Follow [HOISDF data preparation](https://github.com/amathislab/HOISDF#dataset-setup). [HO3D training SDF](https://zenodo.org/records/13228003) and [segmentation resources](https://zenodo.org/records/13348980) are provided upstream. DexYCB training SDF must be prepared separately. |
| Grasp labels | Follow [UniHOPE](https://github.com/JoyboyWang/UniHOPE_Pytorch#1-data-preparation) for the annotation downloads. Use dictionaries matching our frame IDs: `grasp_s3_merge.npy` for DexYCB and `grasp_test.npy` for HO3D. |

Download BERT configuration, tokenizer and training initialization:

```bash
hf download google-bert/bert-base-uncased \
  config.json vocab.txt tokenizer_config.json model.safetensors \
  --local-dir bert-base-uncased
```

### Our annotations and text

Download the original descriptions and processed JSON annotations from [Hugging Face](https://huggingface.co/datasets/biubiu0613/GenHOI-data):

```bash
hf download biubiu0613/GenHOI-data genhoi_texts.zip genhoi_annotations.zip \
  --repo-type dataset --local-dir downloads/genhoi
unzip -n downloads/genhoi/genhoi_texts.zip -d datasets
unzip -n downloads/genhoi/genhoi_annotations.zip -d datasets
```

The text archive preserves dataset-relative paths, so each `.txt` is placed beside its RGB image. The annotation archive contains `dex_ycb_s3_merge.json` and `ho3d_train_data.json`.

A typical directory layout is:

```text
datasets/
├── DexYCB/                 # Subjects, calibration, models and text sidecars
├── HO3D_v2/                # train/, evaluation/, train.txt, evaluation.txt
├── annotations/
│   ├── dex_ycb_s3_merge.json
│   └── ho3d_train_data.json
├── simple_ycb_models/      # <object>/textured_simple_2000.obj, 1,000 vertices
├── ycb_models/             # <object>/points.xyz for HO3D
└── HO3D_SDF/               # sdf_index.npy and train/sdf_processed/
```

DexYCB additionally expects `sdf_data/sdf_index_merge.npy`, `sdf_data/sdf_processed/` and `test/sdf_processed/` under `fast_data_dir`. HO3D training also needs `train/<sequence>/seg/<frame>.jpg` masks.

**Still required separately:** the exact GenHOI merged SDF index and matching grasp dictionaries are not included in the text/JSON release. DexYCB evaluation needs the SDF index and directory listings; training additionally reads SDF samples.

### Configure paths

```bash
cp configs/dexycb.json config.local.json
cp configs/ho3d.json config.ho3d.local.json
```

Edit these two local JSON files to match your directories. Relative paths resolve from the repository root. If RGB images are stored elsewhere, copy the extracted text tree to the corresponding image root while preserving relative paths. Use `--config /path/to/config.json` to select another configuration.

### About the text descriptions

Texts were generated offline with [InstructBLIP](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip), describing the object, hand and their interaction. Downloading our existing text files is sufficient for training; no caption-generation service is needed.

A reference structure for new descriptions is:

```text
Object: {category}, {appearance}, {orientation}.
Hand: {finger configuration}, {hand orientation}.
Interaction: {action}, {contact}.
```

This illustrates the semantic structure; the exact historical generator variant and executable prompt are not included. Save new descriptions as UTF-8 `.txt` files with the same basename as the RGB image.

## 3. Pretrained models

Download both checkpoints to `ckpts/`:

```bash
hf download biubiu0613/GenHOI dexycb_s3.pth ho3d_dinov2.pth \
  --repo-type model --local-dir ckpts
```

| Dataset | Checkpoint | Image encoder |
| --- | --- | --- |
| DexYCB | [dexycb_s3.pth](https://huggingface.co/biubiu0613/GenHOI/resolve/main/dexycb_s3.pth?download=true) | ResNet-50 |
| HO3Dv2 | [ho3d_dinov2.pth](https://huggingface.co/biubiu0613/GenHOI/resolve/main/ho3d_dinov2.pth?download=true) | Frozen DINOv2 ViT-B/14 |

DexYCB weights use a right-hand **S3 train+val, 17/3** subset rather than strict official 15/2/3 S3. HO3D weights use the official v2 split with an unseen pitcher; checkpoint selection uses seen-object ADD-S. Both checkpoints contain inference weights without optimizer state.

## 4. Evaluation

Prepare the assets and local configurations above, then run:

```bash
# DexYCB
python scripts/check_data.py --dataset dexycb
CUDA_VISIBLE_DEVICES=0 python main/test.py \
  --checkpoint ckpts/dexycb_s3.pth --require-grasp-labels \
  --output-dir outputs/evaluation/dexycb

# HO3Dv2
python scripts/check_data.py --dataset ho3d
CUDA_VISIBLE_DEVICES=0 python main/test_ho3d.py \
  --checkpoint ckpts/ho3d_dinov2.pth --require-grasp-labels \
  --output-dir outputs/evaluation/ho3d
```

DexYCB reads `grasp_s3_merge.npy` from its dataset root; HO3D uses `ho3d_grasp_labels` in its configuration. `--require-grasp-labels` ensures interaction-only evaluation uses the matching labels.

Results are saved in the specified output directory, including ADD/ADD-S, diameter-threshold success and AUC. Add `--max-batches 1 --batch-size 2 --workers 0` for a quick check, or `--check-only` to verify weight loading without dataset inference. Run either entry point with `--help` for more options.

## 5. Training

```bash
# DexYCB
python scripts/check_data.py --training
CUDA_VISIBLE_DEVICES=0 python main/train.py --run-name dexycb_trainval --batch-size 16

# HO3Dv2
python scripts/check_data.py --dataset ho3d --training
CUDA_VISIBLE_DEVICES=0 python main/train_ho3d.py --run-name ho3d_dinov2 --batch-size 16
```

HO3D training also needs the [DINOv2 ViT-B/14 initialization](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth), configured by `dinov2_weights_path`. Defaults are AdamW, learning rate `1e-4`, batch size 16 and 80 epochs. Checkpoints and logs are saved under the configured `output_dir`.

## Citation

If you find this project useful, please cite:

```bibtex
@misc{yang2026genhoi,
  title={GenHOI: Generalized Hand-Object Pose Estimation with Occlusion Awareness},
  author={Hui Yang and Wei Sun and Jian Liu and Jian Xiao and Tao Xie and Hossein Rahmani and Ajmal Saeed Mian and Nicu Sebe and Gim Hee Lee},
  year={2026},
  eprint={2603.19013},
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```

## Acknowledgements and licensing

We thank [HOISDF](https://github.com/amathislab/HOISDF), [UniHOPE](https://github.com/JoyboyWang/UniHOPE_Pytorch), [Keypoint Transformer](https://github.com/shreyashampali/kypt_transformer), [HFL-Net](https://github.com/lzfff12/HFL-Net), [DenseMutualAttention](https://github.com/rongakowang/DenseMutualAttention), [AlignSDF](https://github.com/zerchen/AlignSDF), [PointNet](https://github.com/fxia22/pointnet.pytorch), [manopth](https://github.com/hassony2/manopth) and [DINOv2](https://github.com/facebookresearch/dinov2).

Existing Microsoft/MIT notices and MANO/SMPL+H terms are retained in the respective files. `manopth` retains its [GPL-3.0 license](manopth/LICENSE); DINOv2 retains its upstream Apache-2.0 and additional notices. External datasets, models and annotations remain subject to their providers' terms. An overall GenHOI project license has not yet been selected.
