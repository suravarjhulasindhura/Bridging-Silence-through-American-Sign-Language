# Bridging Silence: Real-Time American Sign Language Recognition

ASL is a critical communication medium for the deaf and hard-of-hearing community.  Despite its importance, effective interaction between sign language users and non-signers remains limited. This  project presents a real-time ASL recognition system using deep learning. The  system is designed to recognize both static and dynamic sign gestures.

It recognizes **ASL alphabet signs (static)** and **ASL words (dynamic)** from a webcam feed, using MediaPipe hand landmarks and deep learning.

| Task | Model | Classes | Accuracy |
|---|---|---|---|
| Static alphabet signs | Conv1D CNN | 28 (A–Z, Space, Delete) | **94.26%** |
| Dynamic word signs | 3-layer stacked LSTM | 5 words | **95%** (small self-recorded dataset) |

Inference runs at **under 50 ms per frame**.

---

## Why landmarks instead of images

Instead of feeding raw pixels to a CNN, the system extracts **21 three-dimensional hand landmarks** per frame with MediaPipe Hands, giving a compact 63-feature vector. This:

- makes training and inference much lighter than image-based models
- reduces sensitivity to background, lighting, and skin tone
- is **privacy-preserving**, since no raw images need to be stored

## Pipeline

```
Webcam frame → MediaPipe Hands (21 × xyz landmarks) → normalization
   ├─ Static:  63-feature vector → Conv1D CNN → letter + confidence
   └─ Dynamic: sequence of frames (≈3 s) → stacked LSTM (128→256→128) → word
```

## Data

- **Static:** ASL alphabet image dataset from Kaggle (`grassknoted/asl-alphabet`), balanced sampling across 28 classes, 80/20 train-test split.
- **Dynamic:** custom webcam recordings of five words (HELLO, THANK YOU, PLEASE, YES, NO), about 3 seconds per sequence, with landmark normalization, sequence padding, and one-hot labels.

## Results and limitations

- The static model is the stronger of the two because it had far more training data.
- The best-recognized dynamic words were THANK YOU, HELLO, and YES.
- Dynamic accuracy comes from a small, single-signer dataset. Next steps are a larger vocabulary (e.g. WLASL), more signers, and two-hand support.

## Tech stack

Python · TensorFlow / Keras · MediaPipe · OpenCV · scikit-learn · NumPy · Matplotlib · Google Colab (GPU)

## Files

| File | Contents |
|---|---|
| `ASL_Recognition_FRESH_START.ipynb` | Static alphabet recognition: data download, landmark extraction, CNN training, evaluation, live webcam demo |
| `Dynamic_ASL_Recognition.ipynb` | Dynamic word recognition: sequence capture, LSTM training, live demo |
| `ASL_Recognition_Research_Report.docx` | Full research report |
| `5305-Final Presentation Group 10.7z` | Final presentation |

## Run it

1. Open a notebook in Google Colab (a GPU runtime is recommended).
2. Run the cells in order. The static notebook asks for a Kaggle API key to download the dataset.
3. Allow webcam access for the real-time demo cells.

---

*Graduate course project, M.S. Applied Statistics & Data Science, The University of Texas at Arlington.*
