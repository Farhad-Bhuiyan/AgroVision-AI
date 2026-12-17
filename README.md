# 🌱 AgroVision AI

### Intelligent Plant Disease Detection System

A deep learning-based web application that identifies crop categories and classifies plant leaf diseases using a custom **Multi-Task Convolutional Neural Network (CNN)**. AgroVision AI combines image classification with a simple Streamlit interface to support initial plant health screening.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Disease%20test%20accuracy-92.00%25-238636)

## Overview

Plant diseases can be difficult to distinguish through manual observation because different crops and diseases may exhibit similar visual symptoms. AgroVision AI uses a trained CNN to analyze a leaf photograph and generate two predictions: the crop category and its most likely disease or healthy condition.

The project was developed in Google Colab using the publicly available PlantVillage dataset and integrated into a local Streamlit web application. It is an academic research prototype, not a field-validated diagnostic service.

## Features

- Upload leaf photographs in JPG, JPEG or PNG format.
- Identify 14 crop categories.
- Classify 38 crop-specific disease and healthy classes.
- Display crop and disease confidence scores.
- Show the three most likely disease classifications.
- Run local inference without retraining the model or requiring a GPU.
- Reproduce the model development and evaluation workflow through a Google Colab notebook.

## System workflow

```mermaid
flowchart TD
    A[Upload leaf image] --> B[RGB conversion and resize to 224 x 224]
    B --> C[Normalize pixel values to 0–1]
    C --> D[Trained shared CNN backbone]
    D --> E[Crop output: 14 classes]
    D --> F[Disease output: 38 classes]
    E --> G[Streamlit prediction results]
    F --> G
    G --> H[Confidence scores and top 3 disease predictions]
```

## Dataset

The project uses the [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset), specifically its color leaf images and leaf-group metadata.

| Property | Value |
| --- | ---: |
| Total images | 54,305 |
| Crop categories | 14 |
| Disease / healthy classes | 38 |
| Training images | 37,744 (69.5%) |
| Validation images | 8,294 (15.3%) |
| Test images | 8,267 (15.2%) |
| Model input | 224 × 224 × 3 (RGB) |
| Batch size | 32 |

The split was created per class using identified leaf groups to reduce leakage between training, validation and testing. No identified leaf-group overlap was found in the original split. Training augmentation includes random flips, rotation, zoom, translation and contrast adjustment.

Supported crops: Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry and Tomato.

## Model architecture

The final model is a custom Multi-Task CNN with one shared feature extractor and two independent softmax classification heads.

```mermaid
flowchart TD
    A[Input: 224 x 224 x 3] --> B[Training-only data augmentation]
    B --> C[Conv block: 32 filters]
    C --> D[Conv block: 64 filters]
    D --> E[Conv block: 128 filters]
    E --> F[Conv block: 256 filters]
    F --> G[Global average pooling]
    G --> H[Dense: 128 units, ReLU]
    H --> I[Dropout: 0.4]
    I --> J[Crop head: 14 softmax outputs]
    I --> K[Disease head: 38 softmax outputs]
```

Each convolutional block uses a 3 × 3 convolution, batch normalization, ReLU and max pooling. The model has **429,940 total parameters**. Shared features allow the network to learn crop identity and disease classification together.

## Experimental results

The following values are the recorded results of the original project experiments, not newly measured benchmarks.

| Metric | Baseline CNN | Multi-Task CNN |
| --- | ---: | ---: |
| Disease validation accuracy | 88.92% | 92.03% |
| Disease test accuracy | 88.58% | **92.00%** |
| Crop validation accuracy | — | 94.74% |
| Crop test accuracy | — | **94.34%** |
| Total parameters | 428,134 | 429,940 |

The multi-task model improved disease test accuracy by **3.42 percentage points** over the baseline CNN on the same test split. Because baseline test results were inspected before the final model was developed, this comparison is exploratory rather than a fully independent final benchmark.

| Final disease test metric | Score |
| --- | ---: |
| Weighted precision | 92.77% |
| Weighted recall | 92.00% |
| Weighted F1-score | 91.90% |
| Macro F1-score | 88.03% |

## Technology stack

| Component | Technology |
| --- | --- |
| Programming language | Python |
| Deep learning | TensorFlow, Keras |
| Data processing | NumPy, Pandas, Pillow |
| Evaluation | scikit-learn, Matplotlib |
| Web application | Streamlit |
| Training environment | Google Colab (NVIDIA T4 GPU used in original experiment) |
| Local development | Visual Studio Code |

## Project structure

Recommended repository layout, including the training source notebook:

```text
AgroVision/
├── app.py
├── requirements.txt
├── README.md
├── notebooks/
│   └── AgroVision_Training.ipynb
├── model/
│   └── AgroVision_Final_MultiTask_CNN.keras
├── data/
│   ├── class_names.json
│   └── crop_names.json
└── test_images/                     # Optional demonstration images
```

The `.keras` file contains the trained model. The JSON files preserve the ordered class mappings used during training. Keep their names, locations and label order unchanged unless you also update the application accordingly.

## Installation and local usage

The application runs directly with Python. A virtual environment, Google Colab, a GPU and the full training dataset are **not required** for local inference.

### 1. Install Python 3.11 (64-bit)

**Recommended: Python 3.11, 64-bit (x86-64) for standard Windows PCs.** Python 3.11 is a practical choice for TensorFlow and Streamlit compatibility. The exact dependency versions in the repository's `requirements.txt` take precedence; the local application has not been independently tested with this Python version.

Download the official installer from [Python 3.11.9](https://www.python.org/downloads/release/python-3119/). On Windows, select **Windows installer (64-bit)** (`python-3.11.9-amd64.exe`), not the embeddable package or source archive. This is a specific installer example, not the latest security release. Where available, prefer a supported Python 3.11 distribution with current security patches.

1. Open the downloaded installer.
2. Tick **Add python.exe to PATH** before clicking **Install Now**.
3. Make sure `pip` is included (enabled by default).
4. Close and reopen your terminal, then verify the installation:

```bash
python --version
python -m pip --version
```

The Python version should report `Python 3.11.x`. On Windows, if several versions are installed, use `py -3.11 --version` and replace `python` with `py -3.11` in every command below. On macOS or Linux, install a compatible 64-bit Python distribution for your operating system and use `python3.11` if needed.

### 2. Download and open the project

- On the GitHub repository page, select **Code → Download ZIP**, then extract the ZIP.
- Open the extracted project folder in VS Code (optional), or open a terminal in the folder containing `app.py`.

### 3. Install the dependencies

Run the following command in the terminal:

```bash
python -m pip install -r requirements.txt
```

If `requirements.txt` is missing, the minimum application dependencies can be installed directly:

```bash
python -m pip install streamlit tensorflow numpy pillow
```

If the `python` command is unavailable on Windows, use `py` instead. On macOS or Linux, use `python3` if necessary. Use the same Python command for both installation and launch. Direct installation uses your existing Python environment and may affect other installed packages. If your OS restricts system Python installations, use a separately installed user-managed Python distribution rather than overriding OS protections.

### 4. Check the model files

The following files must be present before launching:

- `model/AgroVision_Final_MultiTask_CNN.keras`
- `data/class_names.json`
- `data/crop_names.json`

If they are not included in your downloaded repository, obtain them from the project team's trained model export. No retraining is necessary.

### 5. Launch the application

From the directory containing `app.py`, run:

```bash
python -m streamlit run app.py
```

Alternatively, if Streamlit is available on your PATH:

```bash
streamlit run app.py
```

If Streamlit asks for an email address on first launch, leave it blank and press Enter. Open **[http://localhost:8501](http://localhost:8501)** in your browser if it does not open automatically.

### 6. Make a prediction

1. Upload a JPG, JPEG or PNG leaf image (optional samples are in `test_images/`).
2. Click **Analyze Plant**.
3. Review the predicted crop, disease, confidence scores and top three disease predictions.

Keep the terminal running while using the application. Press `Ctrl+C` to stop the local server. For future launches, repeat Step 5; dependencies do not need to be installed again unless they change.

### Troubleshooting

| Problem | Solution |
| --- | --- |
| `python` is not recognized | Install Python, check PATH, or use `py` on Windows / `python3` on macOS or Linux. |
| `No module named streamlit` | Run `python -m pip install -r requirements.txt` using the same interpreter used to launch the app. |
| Model or JSON file not found | Verify the exact filenames and folder structure above. |
| TensorFlow installation or model-loading error | Use a compatible Python and TensorFlow/Keras version; ideally match the project's tested dependency versions. |
| Port 8501 is already in use | Run `python -m streamlit run app.py --server.port 8502` and open `http://localhost:8502`. |

## Training and evaluation in Google Colab

The source notebook is available at [`notebooks/AgroVision_Training.ipynb`](notebooks/AgroVision_Training.ipynb). Rename the cleaned `AgroVision_Clean_Project.ipynb` to `AgroVision_Training.ipynb` when placing it in this folder. The notebook is separate from the web application and is not required to launch it.

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `notebooks/AgroVision_Training.ipynb` and select a GPU runtime if available.
3. Run the setup and Google Drive mount cells. When using the repository checkpoint, copy it to `MyDrive/AgroVision/AgroVision_Final_MultiTask_CNN.keras` first.
4. Download the PlantVillage dataset using the notebook's built-in dataset preparation steps.
5. Set `TRAIN_MODEL = False` to evaluate an existing saved checkpoint in `MyDrive/AgroVision`, or set `TRAIN_MODEL = True` to train a new model.
6. Run the remaining cells to evaluate performance, generate a classification report and confusion matrix, and export the model and label mappings.
7. Copy the exported model and JSON files into the local application folders.

Fresh training may produce different results due to software versions, hardware and training randomness. Preserve the original saved split and checkpoint when reproducing the reported results.

## Limitations

- PlantVillage images are largely captured under controlled conditions; performance on real-world field photographs has not been established.
- The model supports only its 14 crop categories and 38 trained classes. It does not reliably reject unrelated images or unknown diseases.
- Class imbalance affects performance. For example, the final test recall for healthy potato leaves was only 16.67% (4 of 24 images).
- Softmax confidence scores are not guaranteed diagnostic probabilities; the two output heads can disagree.
- The application should be used for preliminary screening, not as a replacement for agricultural experts.

## Future improvements

- Evaluate the model using diverse, independently collected field images.
- Improve class balance and performance on underrepresented categories.
- Add unknown-image detection and confidence calibration.
- Add expert-reviewed disease information and management guidance.
- Explore transfer learning and compare alternative architectures.
- Deploy an online version and conduct farmer usability testing.

## Project team

Developed as an academic machine learning project in the Department of Computer Science and Engineering, Green University of Bangladesh.

| Team member | Student ID |
| --- | --- |
| Humayra Nur | 231002012 |
| Md. Farhad | 241002014 |

Presented to Md. Atikuzzaman, Lecturer, Department of CSE.

## Acknowledgements

- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) — labelled leaf images and leaf-group metadata.
- [Mohanty, Hughes and Salathé (2016), Using Deep Learning for Image-Based Plant Disease Detection](https://doi.org/10.3389/fpls.2016.01419).
- [TensorFlow](https://www.tensorflow.org/), [Keras](https://keras.io/), [Streamlit](https://streamlit.io/) and the open-source Python ecosystem.

## License

No project license has been specified. Review the applicable dataset and third-party library terms before redistributing their contents. Add a project license if the team decides to grant reuse permissions.

---

**AgroVision AI — Applying computer vision to accessible plant health screening.**
