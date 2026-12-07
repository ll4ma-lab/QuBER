# QuBER

[[Paper]](https://arxiv.org/abs/2306.16132) [[Project Website]](https://sites.google.com/view/uois-quber) 

![demo](demo.gif)

This repository contains the source codes for the paper "High-Quality Unknown Object Instance Segmentation via Quadruple Boundary Error Refinement".

The paper has been authored by Seunghyeok Back, Sangbeom Lee, Kangmin Kim, Joosoon Lee, Sungho Shin, Jaemo Maeng, and Kyoobin Lee.

Accepted at **ICRA 2025**

## TODO
- [ ] Add demo code
- [ ] Add more segmentation and refinment baselines (e.g. UCN, CascadePSP)
- [ ] Training instructions


## Install as a package (ll4ma-lab fork)

These changes live on the **`ll4ma` branch** of ll4ma-lab/QuBER (`main` tracks upstream). On that
branch, this fork can be installed as the `quber` package for inference, e.g. as a dependency of
[ll4ma_perception](https://github.com/ll4ma-lab/ll4ma_perception). Only `quber/` is packaged;
`eval/` stays a set of scripts. detectron2 is not on PyPI, so the consuming project must say where
to get it. With uv:

```toml
[project]
dependencies = ["quber"]

[tool.uv.sources]
quber = { git = "https://github.com/ll4ma-lab/QuBER.git", branch = "ll4ma" }
detectron2 = { git = "https://github.com/facebookresearch/detectron2.git", rev = "1e3e13bbf607b54f62205c4c33922521822fb298" }

[tool.uv.extra-build-dependencies]
detectron2 = [{ requirement = "torch", match-runtime = true }]
```

```python
import quber
from quber.predictor import QuBERPredictor

predictor = QuBERPredictor(quber.default_config_path(), weights_file="quber.pth", verbose=False)
```

Changes from upstream:
- `quber/configs/quber.yaml` (also at `configs/quber.yaml`): `ERROR_TYPE: "e3"` and `EEE_MASK_ON: False`,
  so the config matches the released checkpoint.
- `quber/data/__init__.py` registers only the metadata needed at inference time (the `datasets`
  module was never released).
- `import quber` no longer imports the training-only mappers/evaluator eagerly, so inference does not
  need panopticapi, pyfastnoisesimd or pycocotools (they are in the `train` extra).
- `QuBERPredictor` honours `weights_file`, takes `device` and `verbose`; `lmffNet` takes `device` and
  loads on CPU first.
- `eval/preprocess_utils.py` moved to `quber/preprocess_utils.py` (a shim remains).
- Fixes: `np.bool` (removed in numpy 1.24); `SAM.predict` crashed on any dataset except OCID.

## Install (original instructions)
Tested on Ubuntu, PyTorch 1.10, CUDA 11.3, 
```
conda create -n quber python=3.8
conda activate quber

# for CUDA 11.8, install torch, detectron2
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Install Grounded-SAM 
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything
cd Grounded-Segment-Anything
export AM_I_DOCKER=False
export BUILD_WITH_CUDA=True
export CUDA_HOME=/usr/local/cuda-11.8/
python -m pip install -e segment_anything
pip install --no-build-isolation -e GroundingDINO

# install other dependencies
pip install git+https://github.com/cocodataset/panopticapi.git
pip install -r requirements.txt
```

## Dataset & Checkpoints

Download the following dataset to `datasets` folder.
- OSD Dataset: [[link]](https://drive.google.com/file/d/14qbSntF8ZXwJbZzwe-929EA6QP35dfF-/view?usp=sharing)
- OCID Dataset: [[link]](https://drive.google.com/file/d/1lCsNxoN50CM1efTAg95eK7bZwPL7YjKq/view?usp=sharing)
- UOAIS-SIM: [[link]](https://drive.google.com/file/d/1yN6ixntOxQRx-UFPV9-wi9R7iODJh-Nw/view?usp=drive_link)
- checkpoints: [[link]](https://drive.google.com/drive/folders/1XbNarummh1C49n_pGsvCRJ9yHZIOITym?usp=sharing)


## Evaluation

```
python eval/run_eval.py \
    --base-model sam \
    --refiner-model quber \
    --test-dataset OSD \
    --visualize --config configs/quber.yaml
```



## Contact

Should you have any questions or comments about our project, feel free to reach out to us at <shback@kimm.re.kr> or open an issue in this repository.
