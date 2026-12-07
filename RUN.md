
Tested on Ubuntu, PyTorch 1.10, CUDA 11.3, 
```
conda create -n quber python=3.8
conda activate quber

# for CUDA 11.8, install torch, detectron2
conda install pytorch==1.10.0 torchvision==0.11.0 torchaudio==0.10.0 cudatoolkit=11.3 -c pytorch -c conda-forge
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Install Grounded-SAM by following the instruction at https://github.com/IDEA-Research/Grounded-Segment-Anything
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


# TODO
- [ ] Add demo code
- [ ] Add more segmentation and refinment baselines (e.g. UCN, CascadePSP)
- [ ] Training instructions


CUDA_VISIBLE_DEVICES=0 python eval/run_eval.py --base-model grounded-sam --test-dataset OSD --visualize --config configs/quber.yaml


## Datasets

# UOIS
https://drive.google.com/uc?export=download&id=1nbYuSjx7kukRPG7i-zq9G6ZBHcS2yhFs

# OSD
https://drive.google.com/file/d/14qbSntF8ZXwJbZzwe-929EA6QP35dfF-/view?usp=sharing

# OCID
https://drive.google.com/file/d/1lCsNxoN50CM1efTAg95eK7bZwPL7YjKq/view?usp=sharing


# UOAIS-Sim
https://drive.google.com/file/d/1yN6ixntOxQRx-UFPV9-wi9R7iODJh-Nw/view?usp=drive_link




python -m pip install detectron2 -f \
  https://dl.fbaipublicfiles.com/detectron2/wheels/cu113/torch1.10/index.html

pip install git+https://github.com/cocodataset/panopticapi.git

pip install timm ninja pyfastnoisesimd monai opencv-python matplotlib imgviz rapidfuzz termcolor imageio setuptools==59.5.0 numpy==1.23.1 pyyaml==5.4.1 open3d easydict

DETECTRON2_DATASETS=

# MSMFormer
pip install -r UnseenObjectsWithMeanShift requirement.txt 
cd UnseenObjectsWithMeanShift/MSMFormer/meanshiftformer/modeling/pixel_decoder/ops && sh make.sh

# RICE
pip install torch_geometric==1.7.2 torch_scatter torch_sparse==0.6.13

# uoais
cd uoais && python setup.py install build

# CascadePSP
pip install segmentation_refinement
```

