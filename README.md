# YOLOv8 + AlphaPose Real-time Viewer

This script integrates **YOLOv8** (for person detection) with **AlphaPose** (for pose estimation) to detect pedestrians and draw skeletons in real-time from a video file.

---

## 📋 What This Code Does

- YOLOv8 detects pedestrians in each frame.
- Each person is cropped.
- AlphaPose estimates 17 COCO keypoints (skeleton) for each person.
- Skeleton is drawn on the original frame.
- Video is displayed with bounding boxes + skeletons.

**Output:** Real-time video window with annotations (view‑only, no files saved).

---

## Folder Structure

Your script `yolo_alpha.py` must be placed **inside the AlphaPose root folder**:

```
D:\pedestrain\
└── AlphaPose\                       # Cloned from GitHub
    ├── configs\                     # AlphaPose config files
    ├── pretrained_models\           # Model weights
    │   └── fast_res50_256x192.pth   # Pose model (110 MB)
    ├── detector\                    # YOLO detector files
    ├── yolo_alpha.py                # ← YOUR SCRIPT (place here)
    └── ...
```

---

##  Setup Instructions

### 1. Clone AlphaPose

Open **Anaconda Prompt** and run:

```bash
D:
cd D:\pedestrain
git clone https://github.com/MVIG-SJTU/AlphaPose.git
cd AlphaPose
```

### 2. Create Conda Environment

```bash
conda create -n alphapose python=3.7 -y
conda activate alphapose
```

### 3. Install PyTorch with CUDA (GPU)

```bash
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch -y
```

> If you don't have a GPU, install CPU-only: `conda install pytorch torchvision torchaudio cpuonly -c pytorch -y`

### 4. Install Dependencies

```bash
pip install cython==0.27.3
pip install easydict halpecocotools munkres natsort opencv-python pyyaml scipy tensorboardx terminaltables timm==0.1.20 tqdm visdom jinja2 typeguard pycocotools ultralytics
```

### 5. Build AlphaPose

```bash
python setup.py build develop
```

### 6. Download Model Weights

**Pose model** (`fast_res50_256x192.pth`) – 110 MB

```bash
python -m pip install gdown
python -m gdown 1kQhnMRURFiy7NsdS8EFL-8vtqEXOgECn -O pretrained_models/fast_res50_256x192.pth
```

If `gdown` fails, download manually from [this link](https://drive.google.com/uc?export=download&id=1kQhnMRURFiy7NsdS8EFL-8vtqEXOgECn) and save to `pretrained_models/`.

**YOLO detection model** (`yolov3-spp.weights`) – 240 MB

```bash
curl -L -o detector/yolo/data/yolov3-spp.weights https://pjreddie.com/media/files/yolov3-spp.weights
```

---

##  Run the Script

1. Copy `yolo_alpha.py` to `D:\pedestrain\AlphaPose\`.
2. Open Anaconda Prompt and activate the environment:
   ```bash
   conda activate alphapose
   cd D:\pedestrain\AlphaPose
   python yolo_alpha.py
   ```

3. Modify the video path inside `yolo_alpha.py` if needed:
   ```python
   VIDEO_PATH = "D:/pedestrain/gp_set_0001/gp_set_0001_vid_0003.MP4"
   ```

---

## Controls

| Key | Action |
|-----|--------|
| `q` | Quit the video display |

---

##  Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'alphapose'` | Run from AlphaPose root: `cd D:\pedestrain\AlphaPose` |
| `CUDA out of memory` | Use CPU by changing `DEVICE = 'cpu'` in the script |
| Slow processing | Ensure GPU is being used: `torch.cuda.is_available()` should return `True` |
| Video not opening | Verify the video file path exists and is valid |

---

##  Credits

- **AlphaPose**: [https://github.com/MVIG-SJTU/AlphaPose](https://github.com/MVIG-SJTU/AlphaPose)
- **YOLOv8**: [https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

---

**Happy coding!** 🚀
