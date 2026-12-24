# Ariex
### Webcam-Based Gaze Estimation and Screen Heatmap Visualization

Ariex is a computer vision project that estimates a user's screen gaze using a standard webcam. It combines facial landmark detection, deep learning-based gaze estimation, head-pose estimation, and machine learning-based screen calibration to map gaze direction to screen coordinates.

The system provides real-time gaze visualization, dwell-time heatmap generation, and a preliminary positional accuracy evaluation.

## Features

- **Facial Landmark Detection:** Detects facial landmarks using MediaPipe Face Landmarker.
- **Eye Region Extraction:** Identifies and extracts left and right eye regions.
- **3D Gaze Estimation:** Estimates gaze direction using OpenVINO's gaze-estimation model.
- **Head Pose Estimation:** Predicts yaw, pitch, and roll using a dedicated OpenVINO model.
- **Nine-Point Screen Calibration:** Maps gaze features to screen coordinates using Ridge Regression.
- **Real-Time Gaze Tracking:** Displays the estimated gaze position on a screen representation.
- **Dwell-Time Heatmap:** Accumulates estimated gaze dwell time and visualizes spatial distribution.
- **Accuracy Evaluation:** Evaluates positional error across nine screen locations.

## System Architecture

```text
                 Webcam Input
                      |
                      v
             MediaPipe Face Landmarker
                      |
                      v
              Eye Region Extraction
                      |
              +-------+-------+
              |               |
              v               v
        Gaze Estimation   Head Pose Estimation
        (OpenVINO)          (OpenVINO)
              |               |
              +-------+-------+
                      |
                      v
               3D Gaze Vector
                      |
                      v
             Gaze Feature Extraction
                 (X and Y)
                      |
                      v
              Screen Calibration
              StandardScaler
              Ridge Regression
                      |
                      v
             Predicted Screen Position
                      |
                      v
                EMA Smoothing
                      |
              +-------+-------+
              |               |
              v               v
         Live Gaze       Dwell-Time
         Visualization    Heatmap
```

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| OpenCV | Webcam capture and image processing |
| MediaPipe | Facial landmark detection |
| OpenVINO | Gaze and head-pose inference |
| NumPy | Numerical operations |
| Pandas | Dataset processing |
| Scikit-learn | Screen calibration and regression |
| Matplotlib | Data visualization |
| Joblib | Model serialization |

## Models

**1. MediaPipe Face Landmarker**

Used to detect facial landmarks and locate the eye regions.

**2. Gaze Estimation ADAS 0002**

An OpenVINO model that estimates a 3D gaze vector from the left-eye image, right-eye image, and head-pose angles.

**3. Head Pose Estimation ADAS 0001**

An OpenVINO model that estimates:
- Yaw
- Pitch
- Roll

**4. Screen Calibration Model**

A Scikit-learn Pipeline containing:
- StandardScaler
- Ridge Regression (`alpha=0.01`)

The calibration model uses the X and Y components of the estimated gaze vector to predict screen X and Y coordinates.

## Calibration Methodology

A nine-point calibration procedure was implemented to collect gaze samples across the screen.

The calibration targets are arranged in a 3 × 3 grid:

| | | |
|---|---|---|
| Top-left | Top-centre | Top-right |
| Middle-left | Centre | Middle-right |
| Bottom-left | Bottom-centre | Bottom-right |

The collected observations are stored in a CSV dataset. The trained regression pipeline maps gaze features to screen coordinates.

## Accuracy Evaluation

The system was evaluated on a screen resolution of **1536 × 960 pixels**, using nine target locations.

A total of 508 valid samples were collected.

### Overall Results

| Metric | Result |
|---|---:|
| Mean Absolute X Error | 152.04 px |
| Mean Absolute Y Error | 108.99 px |
| Mean Euclidean Error | 203.67 px |
| Median Euclidean Error | 180.25 px |
| 90th Percentile Error | 316.24 px |

### Mean Positional Error by Target

| Target | Mean Error |
|---|---:|
| Top-left | 455.97 px |
| Top-centre | 163.99 px |
| Top-right | 132.79 px |
| Middle-left | 136.89 px |
| Centre | 258.07 px |
| Middle-right | 191.16 px |
| Bottom-left | 100.81 px |
| Bottom-centre | 208.23 px |
| Bottom-right | 183.12 px |

The results show that accuracy varies across the screen. The bottom-left target had the lowest mean positional error, while the top-left target had the highest.

**Evaluation limitation:** These measurements were collected at the same nine target locations used during calibration, using fresh observations. This is a preliminary evaluation, not independent validation on unseen screen locations. Results are specific to the tested user and hardware setup.

## Gaze Heatmap

Ariex generates a live heatmap by accumulating estimated gaze dwell time.

The implementation:
- Converts predicted screen coordinates into heatmap coordinates.
- Accumulates elapsed time between valid gaze predictions.
- Applies Gaussian blur to produce a spatial density visualization.
- Uses an OpenCV color map to represent accumulated gaze density.
- Supports session reset and saves the resulting heatmap as an image.

The heatmap represents estimated gaze distribution. It does not independently detect or validate eye fixations or visual attention.

## Development Challenges & Engineering Decisions

Building Ariex involved several implementation challenges and experimentation with different approaches.

### 1. Choosing a Face Landmark Detection Approach

**Challenge:** Establishing a reliable way to identify eye regions from webcam frames.

**Approach:** MediaPipe Face Landmarker was integrated to obtain facial landmarks.

**Solution:** Specific landmark indices were selected for both eyes. Bounding rectangles were calculated from these points, with padding added before resizing eye crops to 60 × 60 pixels.

### 2. Integrating the Gaze Estimation Model

**Challenge:** Understanding the model's expected input tensors and preparing webcam images for inference.

**Approach:** The OpenVINO Gaze Estimation ADAS 0002 model was inspected to identify its input and output shapes.

**Solution:** Eye crops were converted from HWC to CHW format, converted to `float32`, and expanded with a batch dimension. The model successfully produced a 3D gaze vector.

### 3. Head Pose Estimation

**Challenge:** Obtaining head orientation information for gaze estimation.

**Initial approach:** OpenCV's `solvePnP` method was explored using selected facial landmarks and a 3D face reference model.

**Limitation:** The resulting head-pose estimates were approximate and required additional geometric assumptions.

**Improved approach:** A dedicated OpenVINO Head Pose Estimation ADAS 0001 model was integrated.

**Solution:** The model provided yaw, pitch, and roll predictions directly from the face image, replacing the earlier approximate geometric approach.

### 4. OpenVINO Device Selection

**Challenge:** Identifying the available inference devices and choosing an appropriate execution target.

**Approach:** OpenVINO device discovery was used to inspect the CPU, Intel integrated GPU, and NVIDIA GPU.

**Decision:** Inference was configured to run on the CPU for the working implementation, avoiding unnecessary device configuration complexity.

### 5. Screen Coordinate Calibration

**Challenge:** Converting a 3D gaze direction into meaningful two-dimensional screen coordinates.

**Initial approach:** A four-point calibration procedure was implemented.

**Limitation:** Four targets provided limited spatial coverage of the screen.

**Improved approach:** The calibration procedure was expanded to nine targets arranged in a 3 × 3 grid.

**Solution:** A calibration dataset was collected and a Scikit-learn regression pipeline was trained to predict screen coordinates from gaze X and Y.

### 6. Calibration Model Selection

**Challenge:** Determining which features produced the most useful screen-coordinate predictions.

**Approaches tested:**
- Gaze X and Y.
- Gaze X and Y with head-pose features.
- Gaze X, Y, and Z with head-pose information.

**Evaluation:** Leave-one-calibration-point-out validation was used to compare feature combinations.

**Decision:** The gaze X and Y feature combination performed better than the tested alternatives, so it was selected for the final calibration model.

### 7. Webcam Mirroring and Coordinate Consistency

**Challenge:** Maintaining consistency between webcam input, calibration observations, and predicted screen coordinates.

**Approach:** Mirrored and unmirrored camera handling was considered during development.

**Solution:** The webcam feed was kept unmirrored in the final pipeline to match the calibration data.

### 8. Gaze Jitter

**Challenge:** The predicted screen position fluctuated slightly between consecutive frames.

**Approach:** Exponential Moving Average (EMA) smoothing was introduced.

**Solution:** A smoothing coefficient of 0.25 was used to reduce visible jitter while retaining responsive movement.

### 9. Accuracy Evaluation

**Challenge:** Verifying whether the live gaze estimates corresponded reasonably to known screen locations.

**Approach:** A separate nine-target evaluation script was implemented.

**Solution:** Fresh gaze samples were collected at each target, and X error, Y error, and Euclidean positional error were calculated.

**Finding:** Accuracy was uneven across screen locations, revealing that the calibration model still needs improvement, particularly around the top-left and centre regions.

### 10. Heatmap Generation

**Challenge:** Turning a stream of predicted screen coordinates into a meaningful spatial visualization.

**Initial approach:** Heatmap intensity was accumulated using gaze sample counts.

**Improved approach:** Accumulation was changed to use elapsed time between valid gaze predictions.

**Solution:** A two-dimensional density accumulator, Gaussian blur, and OpenCV color mapping were used to generate a live heatmap.

### 11. Python Environment and Dependency Conflicts

**Challenge:** VS Code reported unresolved `cv2` imports even though pip reported OpenCV as installed.

**Investigation:** The virtual environment contained both `opencv-python` and `opencv-contrib-python`, which provide overlapping OpenCV files.

**Solution:** Both packages were uninstalled, and the appropriate OpenCV package was installed again. The MediaPipe dependency requirement was checked, and `opencv-contrib-python` was retained.

**Verification:** Both OpenCV and MediaPipe imports succeeded, and `pip check` reported no broken requirements.

### 12. Resource Cleanup and Runtime Messages

**Challenge:** OpenVINO printed accelerator destruction messages when the program exited.

**Finding:** These were cleanup/status messages rather than inference errors.

**Decision:** They were treated as normal resource cleanup output rather than application failures.

## Limitations

- Screen-coordinate accuracy varies considerably across target locations.
- The current evaluation does not establish generalization to unseen screen positions.
- Performance depends on webcam quality, lighting, face visibility, and camera positioning.
- Calibration is specific to the user and hardware setup.
- The heatmap represents predicted gaze dwell time, not validated visual attention or fixation.
- Ariex is an experimental computer vision prototype, not a professional or clinical eye-tracking system.

## Future Improvements

- Improve calibration accuracy and spatial consistency.
- Evaluate on unseen screen locations and additional users.
- Explore more robust calibration techniques.
- Improve robustness to head movement and lighting changes.
- Implement fixation detection and more advanced gaze analytics.
- Add session-level gaze statistics and improved heatmap reporting.

## Research Inspiration

Falch, L., & Lohan, K. S. (2024). *Webcam-based gaze estimation for computer screen interaction*. Frontiers in Robotics and AI.

Ariex is an independent implementation inspired by this research direction, not an exact reproduction of the original paper.

## Project Structure

```text
Ariex/
├── data/
├── models/
│   ├── face_landmarker.task
│   ├── gaze-estimation-adas-0002/
│   ├── head-pose-estimation-adas-0001/
│   └── screen_calibration.joblib
├── outputs/
├── src/
│   ├── live_gaze.py
│   ├── gaze_heatmap.py
│   ├── calibration.py
│   ├── calibration_capture.py
│   ├── train_calibration.py
│   ├── evaluate_accuracy.py
│   └── head_pose_openvino.py
├── docs/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/octabug/Ariex.git
cd Ariex
```

**2. Create and activate a virtual environment**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Verify the installation**

```bash
python -m pip check
```

Ensure the required model files are present in the `models/` directory.

## Running the Project

Run commands from the project root.

**Live gaze tracking**

```bash
python src/live_gaze.py
```

**Live gaze heatmap**

```bash
python src/gaze_heatmap.py
```

Heatmap controls:
- `Q` — Save and quit.
- `R` — Reset the current session.

**Accuracy evaluation**

```bash
python src/evaluate_accuracy.py
```

## Author

GitHub: [@octabug](https://github.com/octabug)