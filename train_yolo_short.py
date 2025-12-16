'''
source /home/scblum/Projects/testbed_cv/.venv/bin/activate
'''

from ultralytics import YOLO
from roboflow import Roboflow

rf = Roboflow(api_key="aVJGJ6p4Nu4bkWgj9LIC")
workspace = rf.workspace("seun-filaoye-pghzu")
project = workspace.project("hanoi-disks-q22j1")
version = project.version(6)
dataset = version.download("yolov11")


training_args = {
    'data': '/home/isecapstone/Downloads/Honaoi_test/hanoi-disks-6/data.yaml',          # Path to dataset YAML
    'epochs': 10000,                     # INCREASED: Maximum epochs for best possible convergence
    'imgsz': 600,                     # Reduce image size (was 800)
    'batch': 16,                         # Reduce batch size (was 16)
    'lr0': 0.01,                      # ORIGINAL: Back to original learning rate
    'lrf': 0.01,                      # ORIGINAL: Back to original final learning rate
    'momentum': 0.937,                 # SGD momentum
    'weight_decay': 0.0002,           # Weight decay for regularization
    'warmup_epochs': 3,               # Warmup epochs for learning rate
    'warmup_momentum': 0.8,           # Warmup momentum
    'box': 7.5,                       # Box loss gain
    'cls': 1.5,                       # Classification loss gain
    'dfl': 1.5,                       # Distribution focal loss gain
    'patience': 10,                 # Early stopping patience (increased)
    'save': True,                     # Save training checkpoints
    'save_period': 20,                # Save checkpoint every N epochs
    'cache': False,                   # Cache images for faster training (disable if low memory)
    'device': 0,                      # UPDATED: Use detected device (GPU or CPU)
    'workers': 8,                     # Number of data loading workers
    'exist_ok': True,                 # Overwrite existing project/name
    'pretrained': True,               # Use pretrained weights
    'optimizer': 'AdamW',               # Optimizer (SGD, Adam, AdamW)
    'verbose': True,                  # Verbose output
    'seed': 0,                        # Random seed for reproducibility
    'deterministic': False,           # Deterministic training for reproducibility
    'single_cls': False,              # Treat as single-class dataset
    'rect': False,                    # Rectangular training
    'cos_lr': False,                   # Enable cosine learning rate scheduler
    'close_mosaic': False,            # Disable mosaic augmentation for last 10 epochs
    'resume': False,                  # Resume from last checkpoint
    'amp': True,                      # Automatic Mixed Precision training
    'fraction': 1.0,                  # Dataset fraction to use
    'profile': False,                 # Profile ONNX and TensorRT speeds
    'freeze': 2,                      # Freeze layers (list of layer indices)
    'multi_scale': False,              # DISABLED: Keep original scale for stability
    'overlap_mask': True,             # Overlap masks during training
    'dropout': .1,                   # Use dropout regularization
    'val': True,                      # Validate/test during training
    
    # ORIGINAL LOW AUGMENTATION PARAMETERS - minimal augmentation for stability
    # https://docs.ultralytics.com/guides/yolo-data-augmentation/#copy-paste-copy_paste
    'bgr': 0,                         # Flips color channels, BGR augmentation (0-1)
    'hsv_h': .0012,                    # HSV-Hue augmentation (±0.015) - original
    'hsv_s': .25,                     # HSV-Saturation augmentation - back to original
    'hsv_v': .25,                     # HSV- Brightness (Value) augmentation - back to original
    'degrees': 10,                  # ORIGINAL:
    'translate': 0.1,               # ORIGINAL: Minimal translation
    'scale': .3,                     # ORIGINAL: Back to original scale variation
    'shear': 10,                     # ORIGINAL: No shear for stability
    'perspective': .001,               # ORIGINAL: No perspective transform
    'flipud': .05,                    # ORIGINAL: No vertical flip
    'fliplr': 0.5,                    # ORIGINAL: Keep horizontal flip
    'mosaic': .3,                    # Mosaic augmentation probability
    'mixup': 0,                    # ORIGINAL: No MixUp
    'copy_paste': 0,                # ORIGINAL: No copy-paste
    'erasing': .3,                   # ORIGINAL: Random erasing back to original value
}
'''
training_args = {
    'data': '/home/isecapstone/Downloads/Honaoi_test/hanoi-disks-6/data.yaml'
}
'''
model = YOLO('yolo11s.pt')  # Downloads pretrained weights automatically

results = model.train(**training_args)