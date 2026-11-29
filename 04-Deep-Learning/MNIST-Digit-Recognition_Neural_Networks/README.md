# Handwritten Digit Recognition — CNN

An interactive handwritten digit recognition app built with a **Convolutional Neural Network (CNN)** trained on the MNIST dataset.

Draw a digit from 0 to 9 or upload an image, and the model predicts which digit it represents.

## Features

- Draw digits using an interactive canvas
- Upload handwritten digit images
- Predict digits from 0 to 9
- Display prediction confidence
- Visualize prediction probabilities
- Preprocess images to match the MNIST input format

## Model Architecture

The CNN was trained using the MNIST dataset.

| Layer | Configuration |
|---|---|
| Input | 28 × 28 × 1 |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | — |
| Dropout | 0.3 |
| Dense | 128 neurons, ReLU |
| Output | 10 neurons, Softmax |

The model learns visual patterns from handwritten digits and predicts one of the ten classes.

## Project Structure

```text
MNIST-Digit-Recognition/
│
├── app.py
├── mnist_cnn.weights.h5
├── requirements.txt
└── README.md
```

## Installation

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Navigate to the project folder**

```bash
cd Machine-Learning-and-AI/04-Deep-Learning/MNIST-Digit-Recognition
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the environment (Windows)**

```bash
venv\Scripts\activate
```

**5. Install dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

The app will open in your browser.

## Model Weights

The trained model weights are stored in:

`mnist_cnn.weights.h5`

Make sure this file is in the same directory as `app.py` before running the application.

The app reconstructs the CNN architecture and loads the trained weights. It does not train the model again when making predictions.

## Technologies Used

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow
- Streamlit Drawable Canvas
- MNIST Dataset

---

**Designed and developed by Erum**

*Deep Learning Project — Handwritten Digit Recognition*