# Computer Vision Pipeline - Jetson Orin Nano Super

A real-time computer vision application built with NVIDIA DeepStream and YOLOv11s object detection, optimized for the Jetson Orin Nano Super edge computing device.

## Overview

This project implements a complete computer vision pipeline that:
- Captures video from an IMX219 CSI camera
- Performs real-time object detection using YOLOv11s
- Tracks detected objects across frames with DeepSORT tracker
- Filters and monitors person detection
- Communicates with external devices (Arduino) via UART protocol
- Displays results with on-screen visualization

## Hardware Requirements

- **Jetson Orin Nano Super**: NVIDIA Jetson Orin Nano Super development kit
- **Camera**: IMX219 CSI camera module (native Jetson CSI interface)
- **Optional**: Arduino or microcontroller for UART communication
- **Power Supply**: 5V/4A recommended

## Software Requirements

- **JetPack**: 5.1.1 or later (includes CUDA, cuDNN, TensorRT)
- **NVIDIA DeepStream**: 6.2 or later
- **Python**: 3.8+
- **GStreamer**: 1.16+
- **NVIDIA GPU drivers**: Latest

### Python Dependencies

```bash
pip install pyserial
```

## Installation

### 1. Prepare Jetson Orin Nano Super

Ensure your Jetson is properly flashed with JetPack:

```bash
sudo apt update
sudo apt upgrade
```

### 2. Install NVIDIA DeepStream

Follow NVIDIA's official installation guide or use their pre-built Docker container:

```bash
sudo apt install deepstream-6.2
```

Verify installation:

```bash
deepstream-app --version
```

### 3. Set Up Python Environment

```bash
git clone <repository-url>
cd Computer_Vision_Pipeline_Jetson_Orin_Nano_Super
pip install -r requirements.txt
```

### 4. Camera Setup

Enable CSI camera on Jetson:

```bash
sudo systemctl restart nvargus-daemon
```

Test camera connection:

```bash
gst-launch-1.0 nvarguscamerasrc ! nvoverlaysink
```

## Project Structure

```
Computer_Vision_Pipeline_Jetson_Orin_Nano_Super/
├── python_src/
│   └── main.py                 # Main application entry point
├── c_src/                       # Optional C/C++ extensions
├── configs/
│   ├── yolo11s_infer.txt       # YOLOv11s inference configuration
│   ├── config_tracker_NvDCF_perf.yml    # NvDCF tracker config
│   └── config_tracker_NvDeepSORT.yml    # DeepSORT tracker config
├── models/
│   ├── labels_yolov11.txt      # YOLOv11s class labels
│   ├── yolo11s.onnx            # YOLOv11s model (ONNX format)
│   ├── yolo11s.onnx_b1_gpu0_fp16.engine  # TensorRT optimized model
│   └── Tracker/
│       ├── resnet50_market1501.etlt      # ResNet50 embedding model
│       └── resnet50_market1501.etlt_b100_gpu0_fp16.engine  # TensorRT format
├── run.sh                       # Shell script launcher
└── README.md                    # This file
```

## Configuration

### YOLOv11s Inference Configuration

Edit `configs/yolo11s_infer.txt` to customize:
- Model path
- GPU batch size
- Input resolution
- Inference interval
- Confidence threshold

Example:

```ini
[property]
gpu-id=0
net-scale-factor=0.0039
model-engine-file=models/yolo11s.onnx_b1_gpu0_fp16.engine
labelfile-path=models/labels_yolov11.txt
batch-size=1
```

### Tracker Configuration

Modify `configs/config_tracker_NvDeepSORT.yml` for:
- Tracking parameters
- Feature extraction model
- Tracking thresholds

## Usage

### Running the Application

**Method 1: Direct Python execution**

```bash
cd python_src
sudo python3 main.py
```

**Method 2: Using shell script**

```bash
chmod +x run.sh
./run.sh
```

**Method 3: With output redirection**

```bash
sudo python3 python_src/main.py > output.log 2>&1
```

### Exit the Application

Press `Ctrl+C` to gracefully shut down the application. The cleanup process will:
- Stop the camera stream
- Release VRAM/RAM
- Destroy the GStreamer pipeline

## Features

### Real-Time Object Detection
- YOLOv11s neural network for accurate object detection
- Hardware-accelerated inference on Jetson GPU
- 30 FPS video processing capability

### Multi-Object Tracking
- DeepSORT tracker for persistent object identification
- Unique ID assignment for each detected person
- Cross-frame tracking capability

### Person Detection Filter
- Specialized filtering for person class (Class ID: 0)
- Customizable confidence thresholds
- Real-time person count display

### UART Communication
- Send detection data to Arduino/microcontroller
- Directional commands (UP, DOWN, LEFT, RIGHT)
- Dead-zone configuration for smooth control

### On-Screen Display (OSD)
- Real-time visualization of detection results
- Bounding boxes around detected persons
- Object ID and tracking information
- Customizable font sizes and colors

## Camera Parameters

**IMX219 Specifications:**
- Resolution: 1920x1080 (1080p)
- Frame Rate: 30 FPS
- Format: NV12 (native)
- Rotation: 180 degrees (configurable)

## Hardware Acceleration

The pipeline leverages Jetson-specific hardware:

| Component | Hardware | Purpose |
|-----------|----------|---------|
| Camera Source | ISP | Image signal processing |
| Video Conversion | VIC | Video image composition |
| Stream Muxing | GPU Memory Controller | Multiple stream management |
| Inference | GPU | YOLOv11s computation |
| Tracking | GPU + CPU | DeepSORT processing |
| Display | Display Controller | HDMI/DP output |

## Performance

**Expected Performance on Jetson Orin Nano Super:**
- Inference FPS: ~20-30
- Detection Latency: 30-50ms
- Memory Usage: ~2-3GB (VRAM)
- CPU Usage: 40-60%

## Troubleshooting

### Camera Not Found

```bash
# Restart camera daemon
sudo systemctl restart nvargus-daemon
```

### Permission Denied Error

```bash
# Add user to video group
sudo usermod -aG video $USER
sudo systemctl restart nvargus-daemon
```

### VRAM Issues

Reduce batch size in configuration:

```ini
batch-size=1
```

### UART Communication Issues

Verify serial port connection:

```bash
ls -l /dev/ttyTHS1
```

Check UART baudrate in code matches device (default: 9600)

### Model Loading Errors

Ensure all model files exist:

```bash
ls -la models/
ls -la configs/
```

## UART Protocol

The application sends directional commands via UART:

| Command | Direction | Value |
|---------|-----------|-------|
| 0 | LEFT | 0x00 |
| 1 | RIGHT | 0x01 |
| 2 | UP | 0x02 |
| 3 | DOWN | 0x03 |

**Serial Configuration:**
- Port: `/dev/ttyTHS1`
- Baudrate: 9600
- Data Bits: 8
- Parity: None
- Stop Bits: 1
- Timeout: 1 second

## Pipeline Architecture

![Vision Processing Pipeline](Imgs/Vision_Processing_Pipeline.jpg)

The pipeline follows this sequence:

```
IMX219 Camera
    ↓
[nvarguscamerasrc] - Capture
    ↓
[capsfilter] - Force 1920x1080, NV12, 30fps
    ↓
[nvvideoconvert] - 180° rotation
    ↓
[nvstreammux] - Stream multiplexing
    ↓
[nvinfer] - YOLOv11s inference
    ↓
[nvtracker] - DeepSORT tracking
    ↓
[nvvideoconvert] - NV12 → RGBA conversion
    ↓
[nvdsosd] - On-screen display
    ↓
[nveglglessink] - Display output
    ↓
HDMI/DP Display
```

## Model Information

### YOLOv11s
- **Framework**: PyTorch
- **Format**: ONNX / TensorRT
- **Input Size**: 640x640
- **Classes**: 80 (COCO dataset)
- **Optimization**: FP16 precision

### ResNet50 (Tracker)
- **Purpose**: Feature extraction for tracking
- **Dataset**: Market1501
- **Output**: 128-d embedding vector
- **Optimization**: FP16 TensorRT engine

## Environment Variables

Optional environment variables:

```bash
export NVIDIA_VISIBLE_DEVICES=0  # GPU ID
export CUDA_VISIBLE_DEVICES=0    # CUDA device
```

## Development

### Code Structure

- **main.py**: 
  - Pipeline initialization
  - Element creation and linking
  - Event loop management
  - Metadata processing

### Key Functions

- `create_pipeline_element()`: Factory for GStreamer elements
- `osd_metada_modifier()`: Metadata processing callback
- `send_UART()`: UART communication handler
- `restart_argus_daemon()`: Camera daemon management

## Performance Optimization

For better performance:

1. **Use TensorRT engines** instead of ONNX models
2. **Enable hardware encoding** if streaming
3. **Reduce OSD updates** for faster processing
4. **Fine-tune confidence thresholds** to reduce false positives

## License

[Add your license here - e.g., MIT, Apache 2.0]

## References

- [NVIDIA DeepStream Documentation](https://docs.nvidia.com/deepstream/dev_guide/)
- [Jetson Orin Nano Super Specs](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/)
- [GStreamer Documentation](https://gstreamer.freedesktop.org/documentation/)
- [YOLOv11 GitHub](https://github.com/ultralytics/ultralytics)

## Support

For issues, questions, or contributions, please:
1. Check the Troubleshooting section
2. Review NVIDIA DeepStream documentation
3. Check camera and driver configuration

## Author

[Chirieac Andrei-Gabriel]

## Acknowledgments

- NVIDIA for DeepStream and Jetson platform
- Ultralytics for YOLOv11
- DeepSORT tracking algorithm developers