# Basketball Live Scoring

A fine-tuned YOLO11n model that detects the **basketball** and the **rim**, plus a demo website that scores automatically whenever the ball goes through the hoop.

| Class | ID |
| --- | --- |
| `basketball` | 0 |
| `rim` | 1 |

## Contents

```
model/basketball.pt   model weights (5.5 MB)
results/              training charts and metrics
demo/                 demo website (FastAPI + HTML page)
run-demo.bat          start the demo on Windows
```

## Results

Measured on the validation set (60 images, 100 objects) with the best weights:

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| All | 0.941 | 0.736 | 0.806 | 0.593 |
| basketball | 0.901 | 0.657 | 0.692 | 0.558 |
| rim | 0.981 | 0.815 | 0.920 | 0.628 |

The rim is detected reliably. The ball is harder: about a third of the balls in the validation set are missed.

![Training curves](results/results.png)

![Precision-recall curve](results/BoxPR_curve.png)

![Confusion matrix](results/confusion_matrix_normalized.png)

The other charts (F1, precision, recall, confusion matrix) and per-epoch metrics are in the [`results/`](results) folder.

### Training setup

| | |
| --- | --- |
| Base model | `yolo11n.pt` (Ultralytics, COCO pretrained) |
| Data | 240 training images, 60 validation images |
| Epochs | 100 |
| Image size | 640 |
| Batch | 4 |
| GPU | NVIDIA RTX 3050 Ti Laptop (4 GB) |
| Training time | about 15 minutes |

All training arguments are in [`results/args.yaml`](results/args.yaml). The dataset is not included in this repository.

## Using the model

```python
from ultralytics import YOLO

model = YOLO("model/basketball.pt")
results = model.predict("image.jpg", conf=0.25)
results[0].show()
```

## Running the demo

1. Install PyTorch for your GPU or CPU from [pytorch.org](https://pytorch.org/get-started/locally/).
2. Install the other packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the server from the repository root:

   ```bash
   python -m uvicorn demo.server:app --port 8002
   ```

   On Windows you can also double-click `run-demo.bat`.

4. Open http://localhost:8002.

Using the demo page (the page itself is in Indonesian):

1. Choose a basketball video (**Video**) or turn on the webcam (**Pakai webcam**).
2. Click **Deteksi ring otomatis** (auto-detect rim). If the rim is not found, click **Tandai ring manual** (mark rim manually) and click both ends of the rim.
3. Click **Mulai hitung** (start counting). Every ball that drops through the rim from above adds to the score.

Videos are processed on your own computer. Nothing is uploaded or stored.

### Optional: team from shirt color

The demo can guess the scoring team from the shooter's shirt color. This needs a person detection model. Download `yolo11n.pt` from [Ultralytics](https://docs.ultralytics.com/models/yolo11/) and place it at `model/yolo11n.pt`. Without it, points go to the team set for each rim on the page.

### Environment variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `MODEL` | Path to the ball and rim model | `model/basketball.pt` |
| `PERSON_MODEL` | Path to the person model | `model/yolo11n.pt` |
| `DEVICE` | Set to `cpu` to force the CPU | GPU when available |

## Limitations

- The training set is small (240 images), so accuracy may drop on other courts, camera angles, or lighting.
- The model does not tell 2-point shots from 3-point shots. The point value is chosen on the demo page.
- A made shot can be missed if a player blocks the ball as it goes through the rim, or if the camera films from the side. The best camera position is behind or in front of the rim.

## License

This model is fine-tuned from YOLO11 by [Ultralytics](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0. The model weights and code in this repository are therefore released under the [AGPL-3.0](LICENSE) license as well. For closed-source commercial use, see the [Ultralytics Enterprise License](https://www.ultralytics.com/license).
