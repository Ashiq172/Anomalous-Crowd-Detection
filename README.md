# Video Anomaly Detection: Violent vs. Normal Classification

This project implements a video classification pipeline designed to distinguish between normal activities and anomalous (violent) events in video clips. It was developed as a collaborative effort by a team of three.

---

## Technical Overview

The system utilizes a two-stage approach for high-accuracy video analysis:

1. **Feature Extraction:** A ResNet-3D (R3D-18) backbone is used to extract spatio-temporal features. Unlike standard 2D networks, R3D-18 processes sequences of frames to capture motion dynamics essential for identifying physical conflict or unusual movement.
2. **Classification:** The extracted feature vectors are processed by a Support Vector Machine (SVM) implemented in Python to perform binary classification (Normal vs. Anomalous).

---

## Prerequisites

To run this project, you will need the following Python libraries:

* torch
* torchvision
* scikit-learn
* opencv-python
* numpy

---

## Installation and Usage

1. **Clone the repository:**
   git clone git@github.com:username/repository-name.git

2. **Install the required packages:**
   pip install torch torchvision scikit-learn opencv-python numpy

3. **Run the classifier:**
   python classify.py --input path/to/video.mp4

---

## Project Structure

* /models: Contains the R3D-18 weights and the trained SVM model.
* /scripts: Utility scripts for video preprocessing and frame extraction.
* classify.py: The main script for running inference on new video files.

---

## Contributors

* Dhruva Iyer
* A Ashiq Rasool
* Zaid Nemat Khan

---

## License

This project is available under the MIT License. See the LICENSE file for more information.