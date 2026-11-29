# GenHOI

Training and evaluation for **DexYCB unseen grasping** and **HO3Dv2 unseen pitcher**. Both datasets use `main/model.py`; HO3D adds the frozen DINOv2 ViT-B/14 adapter in `main/model_ho3d.py`.

[Paper](https://arxiv.org/abs/2603.19013) · [Code](https://github.com/huiyang0613/GenHOI) · [Checkpoints](https://huggingface.co/biubiu0613/GenHOI) · [Text and annotations](https://huggingface.co/datasets/biubiu0613/GenHOI-data)

Start with [downloads and data preparation](#downloads-and-data-preparation), then configure [asset paths](#assets-and-paths). For text supervision, see [offline text descriptions](#offline-text-descriptions). Evaluation and training commands are below.

## Checkpoints and unseen protocols

Only these two inference checkpoints are kept in `ckpts/`:

| Checkpoint | Encoder | Training protocol | Unseen test target(s) | Stored epoch |
| --- | --- | --- | --- | ---: |
| [dexycb_s3.pth](https://huggingface.co/biubiu0613/GenHOI/resolve/f1d0d7d4122cda7312cd3861020233137e0ec5c9/dexycb_s3.pth?download=true) | ResNet-50 | S3-style train+val, 17 training targets | gelatin box, bleach cleanser, wood block | 60 |
| [ho3d_dinov2.pth](https://huggingface.co/biubiu0613/GenHOI/resolve/f1d0d7d4122cda7312cd3861020233137e0ec5c9/ho3d_dinov2.pth?download=true) | Frozen DINOv2 ViT-B/14 | Official HO3Dv2 training list | `019_pitcher_base` | 64 |

Weights are distributed separately from the source archive. Both files include the full network, including BERT/DINOv2 parameters where applicable, but contain **no optimizer state**. Strict loading expects 1,073 state entries for DexYCB and 960 for HO3D.

### Download checkpoints

The two inference files are publicly available at [biubiu0613/GenHOI](https://huggingface.co/biubiu0613/GenHOI). Download the verified release revision [`f1d0d7d`](https://huggingface.co/biubiu0613/GenHOI/tree/f1d0d7d4122cda7312cd3861020233137e0ec5c9) from the repository root:

```bash
python -m pip install huggingface_hub==0.36.2
hf download biubiu0613/GenHOI \
  dexycb_s3.pth ho3d_dinov2.pth manifest.json SHA256SUMS \
  --repo-type model --revision f1d0d7d4122cda7312cd3861020233137e0ec5c9 \
  --local-dir ckpts
cd ckpts
sha256sum -c SHA256SUMS
cd ..
```

No Hugging Face login is needed for public downloads. Use these files with `main/test.py` and `main/test_ho3d.py` as shown in [Evaluation](#evaluation). Fresh training and benchmark data require the separate assets listed below.

### DexYCB: current 17/3 protocol versus official S3

The current loader trains on grasped targets **other than IDs 8/12/16** and tests on those three IDs:

- 8: `009_gelatin_box`
- 12: `021_bleach_cleanser`
- 16: `036_wood_block`

These test targets match official S3. However, [official S3](https://github.com/NVlabs/dex-ycb-toolkit/blob/master/dex_ycb_toolkit/dex_ycb.py) has **15 train / 2 validation / 3 test targets**. Its validation targets are ID 4 (`005_tomato_soup_can`) and ID 21 (`061_foam_brick`). Our existing checkpoint's loader includes both in training, giving **17 train / 3 test targets** with no separate validation set.

**Describe this checkpoint as S3 train+val, not a strict reproduction of official 15/2/3 S3.** Changing an evaluation flag or filename cannot change how an existing checkpoint was trained. A strict 15/2/3 result requires a separately trained checkpoint.

The supplied merged annotations also form a **right-hand, preprocessed subset**, with additional SDF-index eligibility filtering. Current eligible counts are **130,827 training** and **23,895 evaluation** frames; GT-grasp filtering leaves **19,361 evaluation** frames for interaction-only object scores. Train/test grasped-target sets do not overlap. Official S3 concerns unseen **grasped targets**: a held-out target may still appear as a static object in training images. It is not a guarantee that its appearance or mesh has never been available.

### HO3Dv2

The 66,034 training annotation IDs exactly match the local official `train.txt`; none overlap `evaluation.txt`. Training uses nine object categories and contains **no pitcher**. SDF availability excludes 28 training records, leaving **66,006**. The official evaluation list has **11,524** frames: **7,694 seen-object** and **3,830 unseen-pitcher** frames. Thus the object holdout is real and follows the official v2 train/evaluation separation; it is not a new random split. See the [official HO3D repository](https://github.com/shreyashampali/ho3d).

The released checkpoint was chosen by **seen-object evaluation ADD-S**, not by unseen-pitcher performance. Disclose this selection rule: seen evaluation acts as a validation subset for this unseen-object experiment, but it is not an independent validation set for reporting official seen/all-object test performance.

Audit the configured assets without building a dataset cache:

```bash
python scripts/audit_splits.py --dataset dexycb
python scripts/audit_splits.py --dataset ho3d
```

The reports include target classes, frame overlap, validation targets used in training, SDF eligibility, and official-list agreement. `--output /path/to/audit.json` saves the report.

## Installation

Validated with Linux, Python 3.9, PyTorch 2.1.0, torchvision 0.16.0, CUDA 11.8:

```bash
git clone https://github.com/huiyang0613/GenHOI.git
cd GenHOI
conda create -n genhoi python=3.9 -y
conda activate genhoi
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Alternatively use `conda env create -f environment.yml`. `manopth` is vendored; no separate installation is needed. PyTorch3D, Open3D, xFormers, Mamba, and custom CUDA extensions are not required.

HO3D DINOv2 needs a local [DINOv2 source checkout](https://github.com/facebookresearch/dinov2), configured by `dinov2_repo_dir`:

```bash
git clone https://github.com/facebookresearch/dinov2.git external/dinov2
```

Use the source version accompanying the checkpoint when reproducing an archived run. The local release setup retains that source under `external/dinov2`, with its upstream notices. It is an external dependency, excluded from the source zip. Fresh training also needs `dinov2_vitb14_pretrain.pth` at `dinov2_weights_path`; inference restores encoder weights from the complete GenHOI checkpoint and does not need that separate pretraining file. Model construction uses the local checkout.

## Downloads and data preparation

The source zip contains code and configuration templates. Download datasets and model assets separately. Raw benchmark downloads do **not** contain GenHOI text descriptions or the exact merged annotations/SDF index used by the retained DexYCB checkpoint.

### Download checklist

| Resource | Download source | Files to obtain / configuration |
| --- | --- | --- |
| DexYCB RGB, labels and calibration | [Official dataset page](https://dex-ycb.github.io/), [complete archive](https://drive.google.com/file/d/18fD8RtWJM_fBi3bsuQTzdjIKxdRYtl57/edit) | All ten subject folders, `calibration/` and `models/` are required. Set `dexycb_data_dir`, `image_fast_path`, `fast_data_dir`. |
| HO3D **v2** | [Official repository and download instructions](https://github.com/shreyashampali/ho3d), [v2 data folder](https://1drv.ms/f/c/11742dd40d1cbdc1/ElPb2rhOCeRMg-dFSM3iwO8B5nS1SgnQJs9F6l28G0pKKg?e=TMuxgr) | Extract `train/`, `evaluation/`, `train.txt`, `evaluation.txt` under `ho3d_data_dir`. This loader expects v2 `.png` images. |
| Canonical YCB geometry | [DexYCB models archive](https://drive.google.com/file/d/1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM/edit) | Keep `<object-name>/points.xyz`; DexYCB reads `dexycb_data_dir/models/`, HO3D reads `object_models_dir`. Both may reference the same canonical models. |
| Simplified YCB meshes | [HOISDF processed assets](https://zenodo.org/records/11668766), file `simple_ycb_models.zip` | All 21 object folders, each containing `textured_simple_2000.obj` with exactly 1,000 vertices; set `simple_object_models_dir`. Do not substitute arbitrary decimations. |
| Processed annotations and SDF | [HOISDF preparation instructions](https://github.com/amathislab/HOISDF#dataset-setup) and the archive table below | Upstream starting assets; the GenHOI-specific merged DexYCB files must still match this checkpoint. |
| Interaction/grasp labels | [UniHOPE annotation instructions](https://github.com/JoyboyWang/UniHOPE_Pytorch#1-data-preparation), [annotation download folder](https://drive.google.com/drive/folders/1ZuafaCkx34atbtz_wAHkc8dikWU0Q5Qz?usp=drive_link) | Select the corresponding dataset/split. Current entries expect `grasp_s3_merge.npy` (DexYCB) and `grasp_test.npy` (HO3D); do not merely rename another split's dictionary. |
| MANO hand parameters | [MANO website](https://mano.is.tue.mpg.de/) | Register, accept the provider's terms, obtain `MANO_RIGHT.pkl` and `MANO_LEFT.pkl`, and put them directly in `mano_model_dir`. These files are not supplied by `manopth`. |
| BERT tokenizer and initialization | [BERT-base-uncased files](https://huggingface.co/google-bert/bert-base-uncased/tree/main) | `config.json`, `vocab.txt`, `tokenizer_config.json`; fresh training additionally needs `model.safetensors` or `pytorch_model.bin`. Set `bert_model_dir`. |
| DINOv2 source and initialization | [Official source/model list](https://github.com/facebookresearch/dinov2), [ViT-B/14 pretraining weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) | HO3D needs the local source checkout. Fresh DINOv2 training also needs the non-register ViT-B/14 weights; set `dinov2_repo_dir` and `dinov2_weights_path`. |
| GenHOI text and JSON annotations | [GenHOI text and JSON bundles](#genhoi-text-and-json-bundles) | Original `.txt` files and the exact two JSON files used by these loaders. |
| GenHOI inference weights | [Public model repository](https://huggingface.co/biubiu0613/GenHOI), [download commands](#download-checkpoints) | `ckpts/dexycb_s3.pth` and `ckpts/ho3d_dinov2.pth`. These are the complete GenHOI inference weights, separate from upstream HOISDF/UniHOPE models. |
| GenHOI split metadata | Matching SDF indices and grasp dictionaries must still be supplied separately | Exact indices/sample ordering and GT-grasp labels are required by the disclosed protocols. The text/JSON ZIPs do not include them. |

### GenHOI text and JSON bundles

The original text and JSON bundles are publicly available at [biubiu0613/GenHOI-data](https://huggingface.co/datasets/biubiu0613/GenHOI-data). The commands below use the verified release revision [`3a831a6`](https://huggingface.co/datasets/biubiu0613/GenHOI-data/tree/3a831a6421bc0bc2941c302e4df97447ed9c2a49).

| File | Contents | Extraction destination |
| --- | --- | --- |
| [genhoi_texts.zip](https://huggingface.co/datasets/biubiu0613/GenHOI-data/resolve/3a831a6421bc0bc2941c302e4df97447ed9c2a49/genhoi_texts.zip?download=true) | 172,965 DexYCB descriptions; 66,034 HO3Dv2 training descriptions; 11,524 HO3Dv2 evaluation descriptions. Original strings and dataset-relative paths are retained. | The shared parent of `DexYCB/` and `HO3D_v2/`, e.g. `datasets/`. |
| [genhoi_annotations.zip](https://huggingface.co/datasets/biubiu0613/GenHOI-data/resolve/3a831a6421bc0bc2941c302e4df97447ed9c2a49/genhoi_annotations.zip?download=true) | `annotations/dex_ycb_s3_merge.json` (172,965 records) and `annotations/ho3d_train_data.json` (66,034 records), copied without rewriting their contents. | `datasets/`, giving `datasets/annotations/`. |
| [manifest.json](https://huggingface.co/datasets/biubiu0613/GenHOI-data/resolve/3a831a6421bc0bc2941c302e4df97447ed9c2a49/manifest.json), [SHA256SUMS](https://huggingface.co/datasets/biubiu0613/GenHOI-data/resolve/3a831a6421bc0bc2941c302e4df97447ed9c2a49/SHA256SUMS) | Text coverage, annotation record counts, archive sizes and SHA256 checksums. | Keep with the downloaded ZIP files. |

Download and install from the GenHOI repository root. Public downloads do not require a Hugging Face login:

```bash
python -m pip install huggingface_hub==0.36.2
GENHOI_DATA_REPO="biubiu0613/GenHOI-data"
hf download "$GENHOI_DATA_REPO" \
  genhoi_texts.zip genhoi_annotations.zip manifest.json SHA256SUMS \
  --repo-type dataset --revision 3a831a6421bc0bc2941c302e4df97447ed9c2a49 \
  --local-dir downloads/genhoi

cd downloads/genhoi
sha256sum -c SHA256SUMS
cd ../..

unzip -n downloads/genhoi/genhoi_texts.zip -d datasets
unzip -n downloads/genhoi/genhoi_annotations.zip -d datasets
```

`unzip -n` preserves files already present. A description is placed beside its corresponding RGB image, for example `datasets/DexYCB/<subject>/<sequence>/<camera>/color_<frame>.txt` or `datasets/HO3D_v2/train/<sequence>/rgb/<frame>.txt`. The archives do not include RGB images; obtain the raw benchmarks separately. With this layout, the portable JSON configuration templates already use the correct dataset and annotation roots.

If your raw data is elsewhere, extract into a staging directory and copy the contents of `DexYCB/` and `HO3D_v2/` into the respective existing dataset roots, preserving every relative path. Set `annotation_dir` to the extracted `annotations/` folder. The text bundle contains original descriptions, so users can train with those strings without regenerating captions or choosing a new prompt.

These two archives contain **text and JSON only**. Matching SDF indices/sample files, grasp-label dictionaries, geometry, MANO and weights remain separate inputs. Extracting the ZIP files alone does not satisfy every asset check.

All 172,965 DexYCB annotation records and 66,034 HO3D training records have matching text files. Of the 250,523 original text files, **102 are empty or whitespace-only**; their paths are recorded in `GENHOI_TEXT_MANIFEST.json` inside the text ZIP and in `manifest.json`. They are preserved as found, without silently generating replacements or changing the historical training corpus.

### Prepare DexYCB

1. From the [official download page](https://dex-ycb.github.io/), download either the complete [`dex-ycb-20210415.tar.gz` archive](https://drive.google.com/file/d/18fD8RtWJM_fBi3bsuQTzdjIKxdRYtl57/edit) (119 GB compressed), or all ten subject archives plus [`calibration.tar.gz`](https://drive.google.com/file/d/1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ/edit) and [`models.tar.gz`](https://drive.google.com/file/d/1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM/edit). The separate BOP archive is not used by these loaders. S3 spans all subjects; downloading one subject does not prepare this split.
2. Extract to `datasets/DexYCB` or another configured root. For the simplest setup, point `dexycb_data_dir`, `image_fast_path` and `fast_data_dir` at that same root. Keep original RGB `.jpg`, label `.npz`, camera calibration and model folders in place.
3. Supply `dex_ycb_s3_merge.json`, the matching `sdf_data/sdf_index_merge.npy`, and the two `sdf_processed/` directories shown below. The merged JSON and index are experiment-specific inputs; downloading an unrelated official split JSON is insufficient.
4. For training, install the original per-frame descriptions from `genhoi_texts.zip`. The generation example below is for creating new descriptions, not a requirement when using the original text bundle. For interaction-only object evaluation, supply the matching `grasp_s3_merge.npy` and use `--require-grasp-labels`.
5. Configure `config.local.json`, then run `python scripts/check_data.py` and `python scripts/audit_splits.py --dataset dexycb` before evaluation. Add `--training` to the asset check for a fresh run.

### Prepare HO3Dv2

1. Follow the [official HO3D repository](https://github.com/shreyashampali/ho3d) to download **version 2**, using its v2 data folder above. Version 3 and H2O are separate releases and are not substitutes for this loader. Preserve the official frame lists and `sequence/rgb`, `sequence/meta` structure.
2. For evaluation, prepare canonical YCB geometry, simplified meshes, MANO, BERT configuration/tokenizer, the local DINOv2 checkout and the GenHOI checkpoint. No training SDF or text generation is needed for HO3D evaluation.
3. For training, additionally prepare `ho3d_train_data.json`, `<ho3d_sdf_dir>/sdf_index.npy`, `<ho3d_sdf_dir>/train/sdf_processed/`, and segmentation masks at `train/<sequence>/seg/<frame>.jpg`. Prepare text sidecars at `train/<sequence>/rgb/<frame>.txt`.
4. Configure `config.ho3d.local.json`, then run `python scripts/check_data.py --dataset ho3d` and `python scripts/audit_splits.py --dataset ho3d`. Add `--training` to the asset check for training assets. The checker verifies root assets; loaders validate individual frame files during use.

The official repository also provides [complete v2 ground truth](https://1drv.ms/f/c/11742dd40d1cbdc1/IgA0oecDKjYpT6ECgNJ0BdjTAVJx0x4m9TvmPgKgyAGA0fw?e=WbPVmV) for use with its hand-evaluation tools. Our current entry exports predictions with `--export-mano`; it does not automatically load that separate GT release for full hand scoring.

### Upstream preprocessing archives and GenHOI-specific files

The [HOISDF repository](https://github.com/amathislab/HOISDF) documents the following public resources:

| Source | Archive / use here |
| --- | --- |
| [Processed annotations and objects](https://zenodo.org/records/11668766) | `annotations.zip`: upstream DexYCB/HO3D annotation files; `simple_ycb_models.zip`: simplified geometry; `test.zip`: upstream DexYCB test SDF. |
| [Additional processed SDF](https://zenodo.org/records/13228003) | `train_ho3d.zip`: real HO3Dv2 training SDF; `full_test_dexycb.zip`: upstream full-test SDF. `render_sdf_ho3d.zip` concerns rendered augmentation and is not required by the retained real-image HO3D run. |
| [HO3D rendered images and segmentation masks](https://zenodo.org/records/13348980) | `render_data_ho3d.zip`; consult the upstream preparation instructions for segmentation resources. This GenHOI run does not require adding rendered training frames. |

Unpack archives into a temporary location first, inspect their top-level folders, then place the required files into the layouts below. Archive roots need not match our configuration roots. Check that real-frame segmentation masks resolve to the exact `seg/<frame>.jpg` paths.

**These upstream archives are not a verified replacement for the GenHOI merged S3 bundle.** In particular, `dex_ycb_s3_merge.json`, `sdf_index_merge.npy`, their exact sample ordering, and `grasp_s3_merge.npy` must agree. Our `genhoi_annotations.zip` preserves the exact JSON; the corresponding SDF index and grasp dictionary still need to be supplied separately. The upstream annotation/grasp downloads do not by themselves establish that agreement. A fresh user cannot reproduce the retained DexYCB run from raw benchmark downloads and the text/JSON ZIPs alone.

HOISDF does not distribute DexYCB training SDF in those records because of its size. Its documented alternative is [AlignSDF preprocessing](https://github.com/zerchen/AlignSDF#dataset-preprocessing), followed by HOISDF's `tool/pre_process_sdf.py` in the **upstream repository**. Those scripts are not included here, and rerunning them alone does not reconstruct our merged index. SDF provides geometric training supervision; it is separate from the removed dataset acceleration cache.

## Assets and paths

```bash
cp configs/dexycb.json config.local.json
cp configs/ho3d.json config.ho3d.local.json
# Edit the local JSON files to point to your assets.
```

An explicit `--config /path/to/paths.json` takes precedence; `GENHOI_CONFIG` is also supported. Relative paths resolve against the repository root. Local configurations are ignored by Git and excluded from the source archive.

Shared assets:

- `MANO_RIGHT.pkl` and, for DexYCB pose conversion, `MANO_LEFT.pkl`, obtained separately from [MANO](https://mano.is.tue.mpg.de/), in `mano_model_dir`.
- BERT-base-uncased configuration/tokenizer files (`config.json`, `vocab.txt`, tokenizer configuration) in `bert_model_dir`. Fresh training also needs one PyTorch-compatible weight format, such as `model.safetensors`, from [BERT-base-uncased](https://huggingface.co/google-bert/bert-base-uncased). Inference restores BERT parameters from the GenHOI checkpoint.
- All 21 simplified YCB meshes at `<simple_object_models_dir>/<object-name>/textured_simple_2000.obj`, each with exactly 1,000 vertices.
- Full canonical YCB `points.xyz` models for crop construction and the full-model object metrics.

### DexYCB layout

```text
<dexycb_data_dir>/models/<object-name>/points.xyz
<dexycb_data_dir>/<subject>/<sequence>/<camera>/labels_<frame>.npz
<image_fast_path>/calibration/
<image_fast_path>/<subject>/<sequence>/<camera>/color_<frame>.jpg
<image_fast_path>/<subject>/<sequence>/<camera>/color_<frame>.txt
<annotation_dir>/dex_ycb_s3_merge.json
<fast_data_dir>/sdf_data/sdf_index_merge.npy
<fast_data_dir>/sdf_data/sdf_processed/<sample-name>.npy
<fast_data_dir>/test/sdf_processed/<sample-name>.npy
```

The merged JSON maps `id_<number>` to `color_file`, `label_file`, `mano_side`, `pose_m`, `mano_betas`, `joint_3d`, `joint_2d`, `intrinsics`, `ycb_ids`, `ycb_grasp_ind`, and `pose_y`. Paths are relative to their configured roots. The SDF index describes concatenated hand/object rows; arrays contain `[x, y, z, hand_sdf, object_sdf, class_label]` in meters. Use the checkpoint's preprocessing/index ordering, including the loader's original reverse-index convention. Arbitrarily concatenated indices are not interchangeable.

**No `dataset_cache` directory or cache-generation step is used.** Masks are read lazily from the original label NPZ files; training SDF arrays are read directly through read-only memory maps. Initialization builds only small in-memory lookups. Evaluation retains the same SDF-index-eligible sample IDs, but uses auxiliary SDF placeholders rather than replacing frames with inconsistent SDF row counts. Original SDF annotations are dataset inputs, not generated acceleration caches. The obsolete `dataset_cache_dir` setting has been removed.

### HO3D layout

```text
<ho3d_data_dir>/train.txt
<ho3d_data_dir>/evaluation.txt
<ho3d_data_dir>/train/<sequence>/rgb/<frame>.png
<ho3d_data_dir>/train/<sequence>/rgb/<frame>.txt
<ho3d_data_dir>/train/<sequence>/meta/<frame>.pkl
<ho3d_data_dir>/train/<sequence>/seg/<frame>.jpg
<ho3d_data_dir>/evaluation/<sequence>/rgb/<frame>.png
<ho3d_data_dir>/evaluation/<sequence>/meta/<frame>.pkl
<annotation_dir>/ho3d_train_data.json
<ho3d_sdf_dir>/sdf_index.npy
<ho3d_sdf_dir>/train/sdf_processed/<sequence_frame>.npy
<object_models_dir>/<object-name>/points.xyz
```

HO3D training records contain `seqName_id`, `joints_3d`, `obj_p2ds`, and `mano_params`. Its SDF index is a dictionary from `sequence_frame` to hand/object row counts. Text sidecars are required for HO3D training. Neither raw DexYCB nor raw HO3D alone supplies all experiment-specific preprocessing files; these assets must be supplied separately with the checkpoint data release.

The benchmark loaders use annotated crop/camera/hand-root information. They are conditional pose-evaluation pipelines, not arbitrary-image RGB-only detectors. HO3D camera conversion is `diag(1, -1, -1)` and its object-center depth remains 0.5244322 m. Crops are 256x256 with eight masked 16x16 patches; HO3D evaluation masks are deterministic per sample (`42 + index`). The DINOv2 adapter internally resizes to 224x224 and projects its 768-dimensional pre-norm patch tokens to the original five-level ResNet interface. The encoder stays frozen; the projections and task modules are trainable.

Check assets:

```bash
python scripts/check_data.py
python scripts/check_data.py --dataset ho3d
# Add --training to require fresh-training assets too.
```

## Offline text descriptions

### Generator and training role

The [GenHOI paper, Section 3.1 and Figure 2](https://arxiv.org/html/2603.19013v4#S3.SS1) identifies **InstructBLIP** as the offline image-to-text generator. Its descriptions cover three levels: the object, the hand, and their interaction. The [official InstructBLIP implementation in Salesforce LAVIS](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip) provides the generator and model preparation instructions.

In this repository the pipeline is:

```text
RGB frame + instruction -> InstructBLIP (offline) -> same-basename .txt
RGB frame + stored .txt -> GenHOI -> pose losses + auxiliary text loss (training)
```

`data/dexycb.py` and `data/ho3d.py` load the stored strings. `main/model.py` uses the local **BERT-base-uncased** tokenizer and text/image module. BERT does not create captions. No caption model or online API is invoked by the training/evaluation entry points.

**Historical configuration status:** the original caption-generation script, exact InstructBLIP variant, library revision, decoding settings, original executable prompt and any manual editing rules have not been recovered from this repository or the inspected backups. The paper establishes the generator family and semantic structure, not those implementation details. The example below documents how to create compatible sidecars; it is not an exact reconstruction of the captions used to train the released weights. For an exact training reproduction, use the original description files and matching data bundle.

### Description structure and prompt example

The following is a **paraphrased structural template** for the paper's three semantic levels, not a recovered historical prompt. Fill the braces from the image:

```text
Object: {category}; visible shape/color: {appearance}; orientation: {direction}.
Hand: {finger configuration}; hand orientation: {rotation}.
Interaction: {action}; visible contact: {contact regions}.
```

A practical instruction for generating new descriptions is shown below. It is a new example, and its wording is not claimed to be the original training prompt:

```text
Describe the hand and the object it interacts with in this RGB image.
Write three short English sentences:
1. Identify the object and describe its visible shape, color and orientation.
2. Describe the visible finger configuration and hand orientation.
3. Describe the interaction action and visible hand-object contact.
Use only visible evidence. If a detail is occluded or uncertain, say so.
Return the description only, without a heading, list or explanation.
```

For a new generation run, use RGB as input, avoid feeding GT 3D poses or test grasp labels into the prompt, and record any supplied object-category hint. Save the model ID/revision, LAVIS commit, complete prompt, image preprocessing, decoding arguments and any postprocessing with that run. These are instructions for reproducible new data creation; they do not establish the missing historical settings.

### Example tool usage

Install [LAVIS from its official source](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip#install-from-source) in a separate caption-generation environment. It has its own dependencies; it is not required to run GenHOI. For the example Vicuna-7B variant, follow the upstream [Vicuna weight preparation instructions](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip#prepare-vicuna-weights) and set `llm_model` in the corresponding LAVIS model configuration before running:

```python
from pathlib import Path
import torch
from PIL import Image
from lavis.models import load_model_and_preprocess

# Example variant only: the historical GenHOI variant is unconfirmed.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, processors, _ = load_model_and_preprocess(
    name="blip2_vicuna_instruct", model_type="vicuna7b",
    is_eval=True, device=device,
)
prompt = """Describe the hand and the object it interacts with in this RGB image.
Write three short English sentences:
1. Identify the object and describe its visible shape, color and orientation.
2. Describe the visible finger configuration and hand orientation.
3. Describe the interaction action and visible hand-object contact.
Use only visible evidence. If a detail is occluded or uncertain, say so.
Return the description only, without a heading, list or explanation."""
image_path = Path("/path/to/sequence/rgb/0000.png")
image = processors["eval"](Image.open(image_path).convert("RGB"))
image = image.unsqueeze(0).to(device)
with torch.inference_mode():
    description = model.generate({"image": image, "prompt": prompt})[0].strip()
if not description:
    raise ValueError(f"Empty description: {image_path}")
# Refuse to overwrite an existing original description.
with image_path.with_suffix(".txt").open("x", encoding="utf-8") as stream:
    stream.write(description + "\n")
```

Load the generator once, then repeat the image preprocessing/generation/save steps for the selected training frame list. The example uses the installed LAVIS generation defaults; pin and record explicit settings when producing a reproducible new set. It has not been run here to regenerate the historical captions. InstructBLIP and its language-model weights retain their upstream usage terms.

### File format and examples from existing data

Save plain UTF-8 English text beside its source RGB image, with the **same basename** and `.txt` extension. Save the generated description, not the instruction, JSON, token IDs or masked text. The loaders read the complete file as a string; they do not require three labeled fields or a fixed sentence order.

```text
DexYCB:
<image_fast_path>/<subject>/<sequence>/<camera>/color_000072.jpg
<image_fast_path>/<subject>/<sequence>/<camera>/color_000072.txt

HO3Dv2 training:
<ho3d_data_dir>/train/<sequence>/rgb/0012.png
<ho3d_data_dir>/train/<sequence>/rgb/0012.txt
```

Two actual local sidecars illustrate the format and show that historical strings can be shorter than the full three-level template:

```text
DexYCB, subject-06 / 20200918_113208 / 839512060362 / color_000072.txt:
The hand is holding the cracker box, with fingers. The cracker box is red and oriented vertically.

HO3Dv2, train / ShSu12 / rgb / 0012.txt:
The hand is touching the sugar box, with fingers. The sugar box is white and yellow, and it is oriented vertically.
```

HO3D training raises an error when a sidecar is absent. DexYCB currently falls back to an empty string; this permits loading but does **not** reproduce text-supervised training. Check that descriptions exist and are nonempty for every selected training frame. Both evaluation loaders accept missing text. In the retained model, the fusion return used here is `loss_text`; its fused features are not passed to the pose decoder, so generating test captions is not required for pose predictions. The auxiliary text module still executes during evaluation and its tokenizer/configuration must remain available.

During training, `data/dataset_util.py::mask_tokens` selects 50% of eligible non-special tokens for the auxiliary masked-language objective. Among selected tokens, 80% become `[MASK]`, 10% become random vocabulary tokens and 10% stay unchanged; unselected target positions are ignored (`-100`). Sidecars store unmasked text. No persistent dataset cache or cache-generation step is involved.

## Evaluation

Verify strict weight loading without dataset inference:

```bash
python main/test.py --checkpoint ckpts/dexycb_s3.pth --check-only
python main/test_ho3d.py --checkpoint ckpts/ho3d_dinov2.pth --check-only
```

Evaluate the two released checkpoints:

```bash
CUDA_VISIBLE_DEVICES=0 python main/test.py \
  --checkpoint ckpts/dexycb_s3.pth --require-grasp-labels \
  --output-dir outputs/evaluation/dexycb

CUDA_VISIBLE_DEVICES=0 python main/test_ho3d.py \
  --checkpoint ckpts/ho3d_dinov2.pth --require-grasp-labels \
  --output-dir outputs/evaluation/ho3d
```

DexYCB automatically finds `DexYCB/grasp_s3_merge.npy` when present; `--grasp-labels` overrides it. HO3D uses configured `ho3d_grasp_labels` (`grasp_test.npy`). These are trusted local pickle-based label dictionaries. `--require-grasp-labels` prevents reporting all-frame scores as interaction-only scores. Missing IDs in a supplied dictionary are errors.

Add `--max-batches 1 --batch-size 2 --workers 0` for a partial check. DexYCB's `--object-only` skips hand metrics. HO3D's `--export-mano` exports `pred_mano.json.gz` in official coordinate/joint order. The local HO3D evaluation metadata used here supplies only hand roots; full hand scores require complete GT or the official evaluation tools.

DexYCB supports disjoint multi-GPU evaluation without padded samples:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 main/test.py \
  --checkpoint ckpts/dexycb_s3.pth --batch-size 8 --workers 2 \
  --output-dir outputs/evaluation/dexycb
```

HO3D evaluation uses one process/GPU. Fix seed, batch size, worker count, and sharding when comparing stochastic inference runs. Reports record partial/full status and the dataset protocol. Evaluation writes `results.json`, `object_results.json`, pickle-free `object_poses.npz`, and `object_errors.npz`; pose shards provide recovery during long runs.

## Object pose metrics

The implementation follows [UniHOPE's evaluator](https://github.com/JoyboyWang/UniHOPE_Pytorch/blob/4978b7db667288d697e8e00d8527b5fd637b6d5f/common/utils/metric.py), pinned to commit `4978b7db667288d697e8e00d8527b5fd637b6d5f`:

- Geometry is in meters. Use all canonical `points.xyz` vertices and a fixed diameter equal to their unposed AABB diagonal.
- ADD averages corresponding-vertex distances. ADD-S averages predicted-to-GT nearest-neighbor distances.
- For threshold success, DexYCB IDs 13/16/20/21 use ADD-S; other targets use ADD. Thus wood block uses ADD-S, while gelatin box, bleach cleanser, and HO3D pitcher use ADD in this policy.
- A prediction succeeds when `error <= fraction * diameter`, with default fractions 0.1 and 0.5. Reports include all frames and GT-grasp frames, object/frame counts, per-object scores, frame-weighted averages, and object-macro averages. Invalid predictions count as failures; duplicate frame IDs are errors.
- `ADD-0.5D_percent` is the symmetry-selected success percentage. `ADD_raw-0.5D_percent` and `ADDS-0.5D_percent` separately expose each distance choice for every object.
- `ADD_AUC_0_to_0.5D_percent` is a distinct, normalized curve integral: `100 * mean(max(1 - (error / D) / 0.5, 0))`. It is not the threshold success percentage.

The old HO3D single-object routine thresholded ADD-S while labeling the output `ADD-50`. Current reports name both distances explicitly; applying ADD-S to the pitcher does not classify it as a symmetric object. Likewise, the [GenHOI paper](https://arxiv.org/html/2603.19013v4) uses an AUC table heading alongside a textual success-rate definition. These ambiguities must be resolved before claiming numerical reproduction of a paper table.

Full-model object measurements for the retained checkpoints, on GT-grasp frames:

| Dataset/group | Frames | Symmetry-selected 0.5D success | Raw ADD-S 0.5D success |
| --- | ---: | ---: | ---: |
| DexYCB current 17/3 subset | 19,361 | 92.22% | 99.98% |
| HO3Dv2 unseen pitcher | 2,735 | 60.22% | 91.04% |

DexYCB's per-object selected success is 90.32% / 86.87% / 100.00%; the object-macro average is 92.40%, distinct from the frame-weighted 92.22%. These measurements describe the disclosed protocols, not a claim of strict official-S3 or paper-table reproduction. Historical training/evaluation artifacts are archived separately from the source tree.

Recompute metrics on CPU without rerunning inference:

```bash
python scripts/evaluate_objects.py \
  --poses outputs/evaluation/dexycb/object_poses.npz \
  --models-dir /path/to/DexYCB/models --dataset dexycb \
  --grasp-labels /path/to/DexYCB/grasp_s3_merge.npy --require-grasp-labels \
  --output-dir outputs/evaluation/dexycb/recomputed
```

For HO3D use `--dataset ho3d`, its canonical-model root, and `grasp_test.npy`. Pose archives contain unique `sample_names`, `object_names`, predicted/GT rotations (Nx3x3) and camera translations in meters (Nx3), plus optional grasp labels and JSON metadata. DexYCB left-hand reflection is undone before storing poses. Full-model scores are separate from the historical 1,000-vertex-template means used for training checkpoint selection.

## Training

```bash
python scripts/check_data.py --training
CUDA_VISIBLE_DEVICES=0 python main/train.py --run-name dexycb_trainval --batch-size 16

python scripts/check_data.py --dataset ho3d --training
CUDA_VISIBLE_DEVICES=0 python main/train_ho3d.py --run-name ho3d_dinov2 --batch-size 16
```

These commands preserve the disclosed current protocols. Distributed training uses `torchrun` with per-GPU batch size:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 \
  main/train_ho3d.py --run-name ho3d_dinov2 --batch-size 16 --epochs 80
```

Defaults are AdamW at 1e-4, StepLR every 9 epochs with factor 0.7, a 1e-5 floor, and 80 epochs. HO3D selects `best_seen_adds.pth.tar` using all-frame seen-object ADD-S on the original simplified meshes. See the model-selection disclosure above. `--max-steps 1 --batch-size 2 --workers 0` validates a training step; HO3D also supports `--smoke-evaluate --max-eval-batches 1 --eval-batch-size 2 --eval-workers 0`.

The two released inference checkpoints cannot restore optimizer state with `--resume`. Use an original training snapshot for resume. To export a training snapshot:

```bash
python scripts/export_checkpoint.py --dataset ho3d \
  --input /path/to/training_snapshot.pth.tar --output /path/to/inference.pth
```

## Source layout and validation

```text
main/model.py                         Shared model core
main/model_ho3d.py                    HO3D encoder adapter
main/train.py, main/test.py           DexYCB entry points
main/train_ho3d.py, main/test_ho3d.py  HO3D entry points
main/ho3d_evaluation.py               HO3D train/test evaluation
common/                              Networks, runtime helpers, metrics
data/                                Dataset loaders and geometry
configs/                             Portable path templates
scripts/                             Asset/split audit, export, packaging
tests/                               CPU regression tests
ckpts/                               The two released inference checkpoints
```

```bash
python -m unittest discover -s tests -v
python scripts/package_release.py
```

`dist/GenHOI-source.zip` contains source, portable configuration templates, this README, and upstream notices/licenses. Datasets, model weights, personal paths, external source checkouts, and historical outputs are excluded. No separate project documentation directory or dataset-cache generator is needed.

Checkpoint SHA256:

```text
697c58ac5f4b017cdc0857a76d1af165c76187176cee8ba50d425ea57d72eb02  dexycb_s3.pth
5285befcc593ec7ad3ba32f1afac27b53ecb168d8d19a6d34e1040ad4a18ad0d  ho3d_dinov2.pth
```

## Attribution and licensing

The repository retains existing upstream notices. No overall GenHOI project license has been selected yet.

- **HOISDF / Keypoint Transformer / HFL-Net / DenseMutualAttention / AlignSDF:** derived implementation files retain their existing Microsoft copyright and MIT license declarations. The original repository attributed these upstream projects. This cleanup does not change those declarations or claim ownership of upstream code.
- **PointNet:** the point encoder retains its source reference to [fxia22/pointnet.pytorch](https://github.com/fxia22/pointnet.pytorch).
- **manopth:** the vendored implementation retains [manopth/LICENSE](manopth/LICENSE), GNU GPL version 3, and its upstream README. Existing local compatibility helpers for loading chumpy models with NumPy 1.26 remain included.
- **MANO loader code:** notices in `manopth/mano/webuser/` remain intact, including the stated MANO/SMPL+H terms. MANO model parameters must be obtained separately and are not packaged.
- **DINOv2:** the optional external source checkout and ViT-B/14 encoder are from [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2). The source checkout retains its upstream Apache-2.0 license and additional upstream notices. No DINOv2 source or pretraining weights are bundled in the source archive.
- **BERT-base-uncased, ResNet weights, DexYCB, HO3D, YCB meshes, and annotations:** external assets are excluded from the source archive and retain their respective provider's terms.

The source package is a reviewable release candidate. Selecting an overall distribution license remains a separate owner decision.

## Object evaluation protocol reference

The independently implemented ADD/ADD-S and diameter-threshold evaluation in
`common/object_metrics.py` follows the public UniHOPE protocol:
<https://github.com/JoyboyWang/UniHOPE_Pytorch>, commit
`4978b7db667288d697e8e00d8527b5fd637b6d5f`. No UniHOPE source is vendored here.
See [Object pose metrics](#object-pose-metrics) for the formulas and protocol details.
