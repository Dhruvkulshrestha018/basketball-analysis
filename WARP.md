# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

## Project Overview

Basketball video analysis system that tracks players and ball movements in basketball game footage using computer vision. The system uses YOLO models for object detection, CLIP for team classification, and generates annotated video output with player and ball tracking overlays.

## Running the Application

```bash
# Run the main analysis pipeline
python3 main.py
```

The pipeline processes video from `input_videos/` and saves annotated output to `output_videos/`.

## Core Architecture

### Pipeline Flow (main.py)

The system follows a sequential processing pipeline:

1. **Video Input**: Load video frames from `input_videos/`
2. **Object Detection**: Detect players and ball using YOLO models
3. **Tracking**: Track objects across frames (players use ByteTrack, ball uses highest confidence detection per frame)
4. **Ball Processing**: Remove false positives and interpolate missing ball positions
5. **Team Assignment**: Use CLIP model to classify player jerseys (default: "white shirt" vs "dark blue shirt")
6. **Visualization**: Draw colored ellipses for players (green/red by team) and triangles for ball
7. **Video Output**: Save annotated video with XVID codec at 20 FPS

### Key Components

**trackers/** - Object detection and tracking
- `PlayerTracker`: Uses YOLO + supervision ByteTrack for multi-object tracking. Processes frames in batches of 20 with 0.5 confidence threshold
- `BallTracker`: Detects ball using YOLO, selects highest confidence detection per frame. Includes `remove_wrong_detections()` (max 25px distance threshold) and `ball_interpolate()` (pandas-based interpolation for missing frames)

**team_assigner/** - Player team classification
- `TeamAssigner`: Uses CLIP model (patrickjohncyh/fashion-clip) to classify player jerseys based on shirt color
- Team assignments reset every 50 frames to handle lighting/angle changes
- Configurable team class names (default: "white shirt" / "dark blue shirt")

**drawers/** - Visualization
- `PlayerTracksDrawer`: Draws colored ellipses at player feet with track IDs (green=team1, red=team2)
- `BallTracksDrawer`: Draws green triangular pointer above ball position

**utils/** - Helper functions
- `video_utils.py`: Video I/O with OpenCV (read frames, save with XVID codec)
- `stubs_utils.py`: Pickle-based caching system for detection results
- `bbox_utils.py`: Bounding box utilities (center point, width calculations)

### Stub/Cache System

All trackers and team assigner support caching via pickle files in `stubs/`:
- `player_tracks_stubs.pkl` - Player detection results
- `ball_tracks_stubs.pkl` - Ball detection results  
- `player_team_stub.pkl` - Team assignment results

When `read_from_stub=True`, cached results are loaded instead of re-running expensive models. This dramatically speeds up development iteration.

## Model Files

Pre-trained YOLO models are stored in `models/`:
- `player_tracker.pt` (~165MB) - Player detection model
- `ball_detector_model.pt` (~165MB) - Ball detection model

CLIP model downloads automatically from HuggingFace on first use of `TeamAssigner.load_model()`.

## Dependencies

Key libraries used:
- `ultralytics` - YOLO object detection
- `supervision` - ByteTrack multi-object tracking
- `transformers` - CLIP model for team classification
- `opencv-python` (cv2) - Video processing
- `PIL` - Image conversion for CLIP
- `pandas` - Ball trajectory interpolation
- `numpy` - Array operations

## Development Notes

### Batch Processing
Detection runs in batches of 20 frames for efficiency. Modify batch size in tracker `detect_frames()` methods if memory issues occur.

### Team Colors
To change team detection, modify `TeamAssigner` initialization:
```python
team_assigner = TeamAssigner(
    team_1_class_name="red jersey",
    team_2_class_name="blue jersey"
)
```

### Visualization Colors
Drawer colors are configurable:
```python
# Default: team_1_color=[0,255,0] (green), team_2_color=[0,0,255] (red)
PlayerTracksDrawer(team_1_color=[255,0,0], team_2_color=[0,255,255])
```

### Path Handling
All modules add `../` to `sys.path` for cross-module imports. When creating new modules, follow this pattern to ensure imports work correctly.

### Training Notebooks
`training_notebooks/` contains Jupyter notebooks for model training. The notebook `basketball_obejct_detection_training.ipynb` shows the training process for detection models.
