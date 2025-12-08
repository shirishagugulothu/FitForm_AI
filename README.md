# FitForm AI - AI Gym Trainer

A computer vision project that tracks gym exercises using webcam and provides real-time feedback on form.

## output video
## Push Ups
https://github.com/user-attachments/assets/39b33d2c-5df0-4edd-8748-77c35136c992

## Squats

https://github.com/user-attachments/assets/cc50054a-34b1-4ae6-9835-022161d829a4

## Lunges

https://github.com/user-attachments/assets/0e4d4dd6-ba46-4881-a5ba-b556793a3345


## What It Does

- Tracks 3 exercises: Squats, Push-ups, Lunges
- Counts reps automatically
- Scores your form (0-100)
- Gives feedback like "Go deeper" or "Keep back straight"
- Works with live webcam or uploaded videos
- Exports data to CSV

## Requirements

- Python 3.8 to 3.11 (not 3.12)
- Webcam
- Windows/Mac/Linux

## Installation

### 1. Create project folder

```bash
mkdir fitform-ai
cd fitform-ai
```

### 2. Create virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### 3. Install packages

```bash
pip install streamlit==1.31.0
pip install streamlit-webrtc==0.47.1
pip install opencv-python==4.9.0.80
pip install mediapipe==0.10.9
pip install numpy==1.24.3
pip install pandas==2.0.3
pip install plotly==5.18.0
pip install pyttsx3==2.90
pip install av==11.0.0
```

Or use requirements.txt:
```bash
pip install -r requirements.txt
```

### 4. Create these files

Copy the code into:
- pose_detector.py
- exercise_logic.py
- app_streamlit.py

### 5. Run

```bash
streamlit run app_streamlit.py
```

Opens at http://localhost:8501

## How It Works

**pose_detector.py**
- Uses MediaPipe to find body joints
- Calculates angles between joints (knee, elbow, hip)
- Smooths noisy data using 5-frame average

**exercise_logic.py**
- Detects which exercise you're doing
- Counts reps by tracking joint angles
- Scores form based on proper technique
- Gives specific feedback

**app_streamlit.py**
- Builds the web interface
- Handles webcam and video processing
- Shows charts and statistics
- Exports data to CSV

## Usage

### Live Webcam

1. Select "Live Webcam" in sidebar
2. Allow camera access
3. Stand 4-6 feet away, full body visible
4. Choose Auto-detect or manual exercise
5. Start exercising

### Video Upload

1. Select "Upload Video"
2. Upload your workout video
3. Click "Process Video"
4. Download results as CSV

## Exercise Detection

**Squats:** Both knees bent equally, upright posture
**Push-ups:** Horizontal body, hands visible, elbows bent
**Lunges:** One leg forward, asymmetric knee angles

## Form Scoring

Starts at 100 points. Deductions for:
- Not going deep enough (20-25 points)
- Poor alignment (15-20 points)
- Bad posture (20-25 points)

## Troubleshooting

**Camera not working**
- Check browser permissions
- Close other apps using camera
- Try Chrome browser
- Refresh page

**No pose detected**
- Better lighting
- Stand 4-6 feet from camera
- Show full body
- Side view works best

**Installation errors**
- Check Python version (3.8-3.11)
- Make sure venv is activated
- Install packages one by one
- Try: `pip install --upgrade pip`

**Slow video processing**
- Normal for large videos
- Watch progress bar
- Processing skips frames for speed

## Customization

Change detection thresholds in exercise_logic.py:

```python
# Stricter squat depth
if avg_knee < 90:  # default is 100

# Deeper push-ups  
if avg_elbow < 80:  # default is 90
```

Change smoothing in pose_detector.py:

```python
# Faster response
deque(maxlen=3)  # default is 5

# More stable
deque(maxlen=7)
```

## File Structure

```
fitform-ai/
├── pose_detector.py      # Pose detection
├── exercise_logic.py     # Exercise tracking
├── app_streamlit.py      # Main app
└── requirements.txt      # Dependencies
```

## Testing

1. Run app
2. Do 10 squats slowly
3. Check rep count = 10
4. Try bad form, see feedback
5. Upload video, verify results
6. Export CSV, check data

## Common Issues

**ModuleNotFoundError**
- Activate venv first
- Reinstall missing package

**Low FPS**
- Close other apps
- Reduce camera resolution
- Normal for older hardware

**Wrong rep count**
- Do full range of motion
- Move slowly
- Stay in frame
- Side view angle

## Tech Stack

- MediaPipe: Pose detection
- OpenCV: Video processing
- Streamlit: Web app
- NumPy: Calculations
- Pandas: Data handling
- Plotly: Charts




