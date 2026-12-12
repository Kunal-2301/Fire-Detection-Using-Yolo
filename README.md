# Early Fire Detection

Real-time fire and smoke detection with YOLO11, wrapped in a Streamlit dashboard. It analyses uploaded
images, a webcam or RTSP/IP-camera streams, raises an alarm in the browser, and keeps an incident log
(Excel report plus evidence images).

![Dashboard](docs/dashboard.png)

## Features

- **Three input sources:** image upload, local webcam, and any number of RTSP / HTTP streams in parallel.
- **Low-latency video:** each camera has a reader thread and a detection thread. YOLO always works on the newest
  frame, so a slow model never makes the picture lag.
- **Fewer false alarms:** a class counts as a real detection only when it appears in at least 5 of the last
  8 analysed frames.
- **Incident handling:** a fire that stays in view is logged once, not once per frame. A per-class cooldown
  decides when it counts as a new incident. Every incident gets an Excel row and an annotated evidence image.
- **Alarm:** the sound plays in the user's browser (not on the server), with a per-camera cooldown and a mute switch.
- **Resilient streams:** automatic reconnect, UDP to TCP fallback for RTSP, credentials masked in the UI.
- **Runtime settings:** confidence and IoU thresholds, detection FPS, cooldowns and reconnect behaviour can be
  changed in the UI and apply to running cameras immediately.

![Incident history](docs/incident_history.png)

## Model

YOLO11s fine-tuned on the [D-Fire dataset](https://github.com/gaiasd/DFireDataset) (21,527 images; 14,122 train /
3,099 val / 4,306 test; classes: smoke, fire; about 9,800 images contain neither, which helps with false alarms).
Training used 640 px images, batch size 32 and early stopping (best epoch 71, stopped at 101 of a 150-epoch budget).

Results on the held-out **test split**:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Smoke | 0.837 | 0.797 | 0.836 | 0.523 |
| Fire | 0.735 | 0.662 | 0.724 | 0.390 |
| **All** | **0.786** | **0.729** | **0.780** | **0.457** |

Inference takes about 1.1 ms per image on the GPU used for evaluation.

| Confusion matrix (normalised) | Precision-recall curve |
|---|---|
| ![Confusion matrix](docs/confusion_matrix.png) | ![PR curve](docs/pr_curve.png) |

![Predictions on test images](docs/test_predictions.jpg)

More plots: [training curves](docs/training_curves.png).

## How it works

```
 image / webcam / RTSP
          │
          ▼
   CameraWorker ── reader thread ──► newest frame ──► detector thread ── YOLO11s
                                                              │
                                      AlarmFilter (5 of last 8 frames)
                                                              │
                                IncidentTracker (new incident or still burning?)
                                       │                          │
                                  AlarmCenter               IncidentLog
                              (browser plays sound)    (Excel row + evidence image)
```

The detection logic lives in `detector/` and does not depend on Streamlit, so it can be tested on its own.
`frontend/` is only the UI: Streamlit pages that call into one shared `Engine` object.

## Project structure

```
app.py                  Streamlit entry point and navigation
detector/
  predict.py            model loading, inference, box drawing, frame-confirmation filter
  camera.py             webcam / RTSP worker (reader + detector threads, reconnect logic)
  incidents.py          incident de-duplication, Excel log, evidence images
  alarms.py             alarm events and cooldown
  settings.py           runtime settings stored as JSON
  engine.py             ties the pieces together for the UI
frontend/
  views/                one module per page
  components/           sidebar, alert banner / alarm sound, live camera view, metric cards
research/trials.ipynb   training and evaluation notebook
prepare_data.py         builds data.yaml (D-Fire, optionally FASDD)
tests/                  unit tests
```

## Getting started

Requires Python 3.10+.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The trained weights are in `model/best.pt`.

Optional configuration (webcam index, default RTSP URL and transport) goes into a `.env` file;
see `.env.example`.

On macOS, allow camera access for the app that starts Streamlit (Terminal, iTerm or VS Code).
Browsers only play audio after you have clicked on the page once.

## Training your own model

1. Download D-Fire and unzip it to `datasets/dfire`.
2. `python prepare_data.py --dfire datasets/dfire` creates `data.yaml`. Pass `--fasdd datasets/fasdd` to add
   [FASDD_CV](https://www.kaggle.com/datasets/yuulind/fasdd-cv-coco) training images (the val and test splits stay D-Fire only).
3. Run `research/trials.ipynb` on a machine with an NVIDIA GPU. It trains, evaluates on the test split and
   copies the best weights to `model/best.pt`.
4. Press "Reload model" on the Settings page, or restart the app.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover incident de-duplication, alarm cooldown, settings persistence, the frame-confirmation filter,
evidence-path safety and the camera worker (using a generated video file and a stubbed detector).

## Limitations

- Fire recall is 0.66 on the test split, so some fires are missed. Lowering the confidence threshold finds more
  of them at the cost of more false alarms.
- The model can confuse sunsets, orange lighting and fog with fire or smoke. The 5-of-8 frame filter reduces
  this for video but not for single images.
- The dashboard has no authentication and listens on localhost only. Put it behind a reverse proxy with
  authentication before exposing it to a network.
- This is a demonstration project, not a certified fire-safety system. Do not rely on it to protect people or property.

## Acknowledgements

- [D-Fire dataset](https://github.com/gaiasd/DFireDataset): de Venâncio et al., "An automatic fire detection system based on
  deep convolutional neural networks for low-power, resource-constrained devices", Neural Computing and Applications, 2022.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

## License

MIT, see [LICENSE](LICENSE). The model uses Ultralytics YOLO, which is released under AGPL-3.0; check its terms
before using this project commercially.
