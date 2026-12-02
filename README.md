# Fire and Smoke Detection

Detects fire and smoke in images, a webcam, or an RTSP stream, using YOLO and Flask.

## Project files

| File | What it does |
|---|---|
| `app.py` | Starts the web app, handles image upload |
| `app/predict.py` | Loads the model, detects, draws boxes, alarm logic |
| `app/live.py` | Webcam and RTSP |
| `app/utils.py` | Image encoding helpers |
| `templates/index.html` | Web page |
| `prepare_data.py` | Creates `data.yaml` for training |
| `research/trials.ipynb` | Training and testing |
| `model/best.pt` | Your trained model (you create this) |

## Datasets

**Main (start here):** [Smoke-Fire-Detection-YOLO (D-Fire)](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo)
about 3 GB, 21,527 images (14,122 train / 3,099 val / 4,306 test), already in YOLO format, listed as CC0.
9,838 of the images have no fire or smoke, which helps reduce false alarms.

**Optional (bigger):** [FASDD_CV, COCO format](https://www.kaggle.com/datasets/yuulind/fasdd-cv-coco)
about 12 GB. This is a re-upload: check the licence of the original on
[Science Data Bank](https://doi.org/10.57760/sciencedb.j00104.00103).

## 1. Install (training computer with NVIDIA GPU)

    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # Linux / macOS

Install the **CUDA** version of PyTorch first, using the command from https://pytorch.org/get-started/locally/
Then:

    pip install -r requirements.txt jupyter

## 2. Download the data

Download the zip from Kaggle and unzip it into `datasets/dfire`.
(For FASDD, unzip into `datasets/fasdd`.)

    python prepare_data.py --dfire datasets/dfire

or, with FASDD:

    python prepare_data.py --dfire datasets/dfire --fasdd datasets/fasdd

## 3. Train

Open `research/trials.ipynb` and run the cells in order. It saves `model/best.pt`.

## 4. Run the app

On another computer, copy `model/best.pt` into the `model` folder, then:

    pip install -r requirements.txt
    python app.py

Open http://localhost:8080

## Getting better accuracy

1. Train on D-Fire first and write down the test results.
2. Try one change at a time: a bigger model, `imgsz=960`, or adding FASDD.
   Compare on the same D-Fire test set.
3. Record video from **your own camera**. Where the model raises a false alarm, add those frames
   to the training images with an empty `.txt` label file. Where it misses fire, label them and add them.
4. Tune `CONFIDENCE` and `AlarmFilter` in `app/predict.py`.

FASDD and D-Fire both include images collected from public sources, so some may overlap with the
D-Fire test set. A small gain after adding FASDD could be partly due to that.

## Note

This is a learning project. Do not use it in place of certified fire alarms.
