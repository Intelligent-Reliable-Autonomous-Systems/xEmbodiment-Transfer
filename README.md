# Installation
1. Clone this repo: 
```bash
git@github.com:Intelligent-Reliable-Autonomous-Systems/xEmbodiment-Transfer.git
```
2. Create conda environment: 
```bash 
conda create -n xembody python=3.12
conda activate xembody
cd xEmbodiment-Transfer
```
3. Install dependencies 
```bash 
pip install -e .
python -m pip install kinova_lfd/envs/base/kortex/kortex_api-2.6.0.post3-py3-none-any.whl
pip install -e ."[mujoco,kortex]"
pip install -e ."[imitation]"
pip install -e ".[perception]"
pip install -e ".[vr]"
```

## Hardware setup
sudo ip addr add 192.168.1.100/24 dev enx6c6e072d4846
sudo ip link set enx6c6e072d4846 up
sudo ip route add 192.168.1.0/24 dev enx6c6e072d4846

### Meta Teleoperation
Install onto Quest Headset: 
https://github.com/dongridong/Meta_for_teleoperation

echo 'SUBSYSTEM=="usb", ATTR{idVendor}=="2833", MODE="0666", GROUP="plugdev"' | sudo tee /etc/udev/rules.d/51-android.rules
sudo udevadm control --reload-rules
sudo udevadm trigger

Quest IP on DRL_24: 192.168.2.118

adb forward tcp:5555 tcp:5555
### Unity app over USB (adb forward tcp:5555 tcp:5555):
python scripts/record/record_gen3.py --robot kortex_tcp_gen3 --teleop vr_headset

### Testing
After installing the above project dependencies, try running 
```bash
python3 scripts/mj_teleop.py --wrist_camera --tabletop_camera
```

### Imitation Learning
To test the recording script in Mujoco, run:
```bash 
python3 scripts/record/record_gen3.py
``` 

# OpenVLA Baseline
The OpenVLA server runs in its own `openvla` conda env. The `openvla/openvla-7b` checkpoint
loads its model code from Hugging Face, and that code needs `transformers==4.40.1` and
`timm` 0.9.x. Those versions conflict with the `imitation` (lerobot) and `perception` (SAM3) extras
in `xembody`. The robot-side client (`scripts/baselines/vla.py`) stays in `xembody` and talks to the
server over HTTP.

## Installation
```bash
conda create -n openvla python=3.12
conda activate openvla
cd xEmbodiment-Transfer
# Install torch first from the CUDA 12.8 index: the PyPI build of torch 2.7.1 is CUDA 12.6 and has no
# kernels for RTX 50xx (Blackwell, compute capability 12.0) GPUs.
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[vla]"
```
The weights are loaded 4-bit quantized (bitsandbytes NF4, ~7 GB of VRAM) so the 7B model fits on a
12 GB GPU. The first start downloads ~15 GB of weights to `~/.cache/huggingface`.

## Running
Start the server (it keeps the weights on the GPU between runs):
```bash
conda activate openvla
openvla_server            # http://127.0.0.1:8004
```
Then, in another terminal:
```bash
conda activate xembody
python -m scripts.baselines.vla --instruction "pick up the red cube"
```

# Human Demonstrations: Object Tracking

Human demos are recorded with the RealSense into a LeRobot dataset plus a raw RGB-D folder:
```bash
python scripts/record/record_human_demo.py --dataset-name human_pick_pink_block --task "Pick the pink block" --num-episodes 5
```

## Installation for Perception Tools
1. Need these libraries installed for human demos
```bash
conda install -c nvidia cuda-nvcc=13.0 cuda-cudart-dev=13.0 cuda-cccl=13.0 libcublas-dev \
    libcusparse-dev libcusolver-dev libcurand-dev cuda-nvrtc-dev=13.0 cuda-profiler-api=13.0
```

2. SAM3 additional installs. Request access to the [checkpoints](https://huggingface.co/facebook/sam3) and log in with `hf auth login` first:
```bash
mkdir -p third_party
git clone https://github.com/facebookresearch/sam3.git third_party/sam3
pip install --no-deps -e third_party/sam3
python -c "from huggingface_hub import hf_hub_download as d; [d('facebook/sam3', f, local_dir='kinova_lfd/.cache/models/sam3') for f in ('config.json', 'sam3.pt')]"
```

4. FoundationPose additional installs. This will take a while
```bash
git clone https://github.com/NVlabs/FoundationPose.git third_party/FoundationPose
# TORCH_CUDA_ARCH_LIST must include your GPU's compute capability, or CUDA calls fail with
# "no kernel image is available" / "Cuda error: 209". Find yours with:
#   nvidia-smi --query-gpu=compute_cap --format=csv,noheader   (e.g. 8.6 = RTX 30xx, 12.0 = RTX 50xx)
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_CUDA_ARCH_LIST="8.6;12.0"
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH
pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"

git clone https://github.com/facebookresearch/pytorch3d.git /tmp/pytorch3d
sed -i 's/-std=c++17/-std=c++20/g' /tmp/pytorch3d/setup.py
pip install --no-build-isolation /tmp/pytorch3d

conda install -c conda-forge libboost-devel eigen
cd third_party/FoundationPose/mycpp
rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
  -DPython3_ROOT_DIR="$CONDA_PREFIX" \
  -DPYBIND11_PYTHON_EXECUTABLE="$CONDA_PREFIX/bin/python"
cmake --build . -j"$(nproc)"
cd ../../..
```

5. HaMeR (hand pose). Additonal installs
```bash
git clone --recursive https://github.com/geopavlakos/hamer third_party/hamer
pip install --no-deps -e third_party/hamer && pip install --no-deps pyrender
mkdir -p kinova_lfd/.cache/models/hamer && cd kinova_lfd/.cache/models/hamer
wget https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz
tar --warning=no-unknown-keyword --exclude=".*" -xf hamer_demo_data.tar.gz && mv _DATA/* . && rmdir _DATA
rm hamer_demo_data.tar.gz
wget https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt -O yolov8_hand_detector.pt
```
   Download `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` from [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) into `kinova_lfd/.cache/models/hamer/data/mano/`. 
```bash
pip install cython json_tricks munkres
pip install --no-build-isolation xtcocotools
MMCV_WITH_OPS=0 pip install --no-build-isolation mmcv==1.5.0
pip install --no-deps -e third_party/hamer/third-party/ViTPose
pip install --no-build-isolation "git+https://github.com/facebookresearch/detectron2.git"
pip install --no-deps iopath==0.1.10
```

5. FoundationPose weights (refiner `2023-10-28-18-33-37`, scorer `2024-01-11-20-02-45`). The server
   links `third_party/FoundationPose/weights` to this folder on startup:
```bash
gdown --folder https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i \
    -O kinova_lfd/.cache/models/foundationpose
```

## Running
Start the servers for the stages you run (each in its own terminal; leave them running between runs):
```bash
sam3_server            # http://127.0.0.1:8001, add --offload-video-to-cpu for long episodes
foundationpose_server  # http://127.0.0.1:8002
hamer_server           # http://127.0.0.1:8003, --detector yolov8 (default) or vitpose
```
Then run any subset of the stages `segmentation`, `pose` and `hand` (default: all three) through one or
more datasets. The object stages track the objects listed in `objects.yaml` (name, SAM3 text prompt,
box size or mesh, symmetry):
```bash
PYTHONPATH=lerobot/src:$PYTHONPATH python scripts/perception/track_human_demo.py \
    --dataset _data/human_demo --episodes 0 1                 # all stages, with check videos
python scripts/perception/track_human_demo.py --dataset _data/human_demo --stages hand --no-overlay
```
Outputs, next to each dataset's `raw/`:
- `segmentation/episode_XXXXXX.npz`: per-object masks (packed bits), boxes, SAM3 scores.
- `6d_pose/episode_XXXXXX.npz`: `T_C_O` (object pose in the camera frame), `valid` (frame has a SAM3
  mask), `registered` (pose from a re-registration), `scores`, `frame_index`, `timestamps`, `intrinsic_k`.
- `6d_pose/meta.json`: objects and configs used.
- `hand_pose/episode_XXXXXX.npz`: per hand (`left`, `right`): `detected`, boxes and scores, MANO
  parameters, `cam_t`, 21 keypoints in the camera frame (`keypoints_3d`) and in pixels (`keypoints_2d`).
  `hand_pose/meta.json` holds the hand config.
- `overlay/` (on by default, `--no-overlay` to skip): `episode_XXXXXX_objects.mp4`, `episode_XXXXXX_hands.mp4`, and
  `episode_XXXXXX_combined.mp4` when both object and hand stages ran.

Notes:
- One SAM3 instance is kept per text prompt (highest average score over the episode).
- FoundationPose re-registers when the object reappears or tracking disagrees with the SAM3 mask.
  Re-registrations are snapped to the symmetric equivalent closest to the last pose, so symmetric
  objects (`symmetry: cube` / `box`) do not flip orientation.
- SAM3 keeps decoded frames on the GPU (about 6 MB per frame), so episodes of more than about
  a minute need `sam3_server --offload-video-to-cpu` on a 12 GB GPU.
- HaMeR keeps the most confident detection of each hand per frame. Its MANO parameters always
  describe a right hand (mirrored for the left hand); use `keypoints_3d`, which already undo that.
