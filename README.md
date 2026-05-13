# RBE/CS 549 Computer Vision - Project 1: MyAutoPano

**Author:** Filippo Marcantoni (fmarcantoni@wpi.edu), Prahladh Raja (pnamboorkrishnam@wpi.edu) (Group 10) 
**Course:** RBE/CS 549 - Computer Vision (Prof. Nitin Sanket)  
**Institution:** Worcester Polytechnic Institute  

---

## Overview

The "MyAutoPano" project explores the evolution of image alignment and panorama stitching, transitioning from classical geometry-based techniques to modern data-driven approaches. The goal is to create a seamless panorama by accurately estimating the homography, a projective transformation between multiple images.

The project is structured into two distinct phases:
* **Phase 1: Traditional Approach:** Focuses on the "classical" pipeline, which explicitly detects features (corners), matches them across images, and uses robust estimators like RANSAC to calculate a homography matrix.
* **Phase 2: Deep Learning Approach:** Shifts the focus to Convolutional Neural Networks (CNNs). This phase explores Supervised and Unsupervised methodologies to estimate homographies directly from image patches, effectively replacing hand-crafted feature extraction with end-to-end learning.

---

## Phase 1: Traditional Approach

The pipeline stitches multiple images into a seamless panorama using classical computer vision techniques. It supports three distinct stitching modes:
* **Basic:** Uses OpenCV's built-in stitcher (for baseline comparison).
* **Planar:** Standard homography-based stitching.
* **Cylindrical:** Projects images onto a cylinder before stitching to reduce distortion in wide-angle panoramas (default).

### **Key Features**
1.  **Corner Detection:** Configurable Harris or Shi-Tomasi detector.
2.  **Adaptive Non-Maximal Suppression (ANMS):** Ensures keypoints are well-distributed across the image.
3.  **Feature Descriptors:** Extracts 8x8 standardized feature vectors from 41x41 patches.
4.  **Feature Matching:** Matches features using SSD and rejects ambiguous matches via Lowe's Ratio Test.
5.  **Robust RANSAC:** * Rejects outliers to estimate robust homographies.
    * Includes **Overlap Rejection**: Automatically aborts stitching if the inlier ratio is too low (< 20%) or total matches are insufficient.
6.  **Global Homography:** Chains pairwise transformations to align all images to a central reference frame.

---

## Phase 2: Deep Learning Approaches

Phase 2 replaces the feature extraction and RANSAC pipeline with a Convolutional Neural Network (CNN) that regresses the homography directly. Both approaches utilize a **HomographyNet** architecture—a VGG-style network with 8 convolutional layers and 2 fully connected layers.

### 1. Data Generation
To train the networks, synthetic data is generated from the MS-COCO dataset[cite: 19]:
* **Patch Extraction ($P_A$):** A square crop of size $128 \times 128$ is extracted from random coordinates within a grayscale image.
* **Perturbation:** The four corners of $P_A$ ($C_A$) are randomly shifted within a range of $\rho = 32$ pixels to obtain perturbed corners $C_B$.
* **Warping ($P_B$):** The inverse homography is applied to the original image, and a second patch $P_B$ is extracted at the same coordinates as $P_A$.
* **Ground Truth:** The label is the 4-point homography $H_{4pt}$, defined as the displacement vectors ($C_B - C_A$).

### 2. Supervised Approach
The Supervised approach treats homography estimation as a regression problem, directly producing eight real-valued numbers representing corner displacements.

* **Architecture:** Uses 8 convolutional layers with filters of 64 for the first four, and 128 for the last 4 with Batch Normalization and ReLU in between each layer. Each two layer is followed by max-pooling, and the sequence is finished with two fully connected layers (1024 units and dropout of 0.5).

* **Input:** Two stacked $128 \times 128$ grayscale patches ($128 \times 128 \times 2$).
* **Loss Function:** Uses Euclidean $L_2$ loss between predicted corner displacements $\tilde{H}$ and ground truth $H_{GT}$.

[DeTone, D., Malisiewicz, T., & Rabinovich, A. (2016). Deep image homography estimation. arXiv preprint arXiv:1606.03798.]

### 3. Unsupervised Approach
The unsupervised approach adapts to scenarios where ground-truth labels are unavailable by minimizing a photometric loss.

* **Tensor DLT:** A differentiable layer that converts the 8-dimensional CNN output into a $3 \times 3$ homography matrix $H.
* **Spatial Transformation Layer:** Based on the Spatial Transformer Network (STN), this layer applies the homography to $P_A$ to produce a warped patch $P_{warped}$ using bilinear interpolation.
* **Loss Function:** Optimizes parameters by minimizing the difference between the warped image and the target image $P_B$.

[Nguyen, T., Chen, S. W., Shivakumar, S. S., Taylor, C. J., & Kumar, V. (2018). Unsupervised deep homography: A fast and robust homography estimation model. IEEE Robotics and Automation Letters, 3(3), 2346-2353.]


## Code Structure
---
```bash
Group10_p1.zip 
│   Phase1/
│   │  ├── Code/
│   │  │    └── Wrapper.py
│   │  └── Data/
│   │       ├── Test/
│   │       └── Train/
│   └── Phase2/ 
│   │  ├── Code/
│   │  │    ├── Train.py
│   │  │    ├── Test.py
│   │  │    ├── Wrapper.py
│   │  │    ├── Misc/
│   │  │    ├── TxtFiles/
│   │  │    └── Network/
│   │  │        ├── __init__.py
│   │  │        └── Network.py
│   │  └── Data/
├── Report.pdf
└── README.md
```
---

## How to Run:

### 1. Create Virtual Environment
```bash
conda create -n xvr-env python=3.11 -y
conda activate xvr-env
pip install --upgrade pip        # keeps wheel installs smooth
```
or

```bash
python3 -m venv .venv
source venv/bin/activate
```
---

### 2. Dependencies

Ensure the following Python libraries are installed. 
*

For Phase 1:
```bash
pip install numpy opencv-python scipy argparse
```
For Phase 2:
```bash
pip install numpy opencv-python python-skimage argparse pytorch_lightning kornia torch torchvision matplotlib termcolor
```

### 3. Run Phase 1: Traditional Approach

* **Input Data:** The path of a set of images to stich in a panorama. Provide the path on line 426 of Wrapper.py.
```bash
parser.add_argument('--path', default='../Phase1/Data/Train/CustomSet1', help='Path to folder containing images')
```
* **Output Data:** 
The outputs will be saved in the `/results` folder created in the base directory.

```bash
1. cd Group10_p1/Phase1/Code
2. python3 Wrapper.py
```

### 4. Run Phase 2: Deep Learning Approaches

#### Train Supervised and Unsupervised Model
* **Input Data:** The path of (i) training dataset, (ii) directory to save checkpoints (default: ./Checkpoints), and (iii) whether the model is supervised or unsupervised (sup or unsup). Provide these and other parameters in the main function defined in Train.py starting at line 317.
```bash
	Parser.add_argument(
		"--BasePath",
		default=".../Phase2/Data",
		help="Base path of images, Default: .../Group10_p1/Phase2/Data",
	)
	Parser.add_argument(
		"--CheckPointPath",
		default="../Checkpoints/",
		help="Path to save Checkpoints, Default: ../Checkpoints/",
	)

	Parser.add_argument(
		"--ModelType",
		default="sup",
		help="Model type, Supervised or Unsupervised? Choose from Sup and Unsup, Default:Unsup",
	)
```

```bash
1. cd Group10_p1/Phase2/Code
2. python3 Train.py
```

* **Output Data:** 
The trained weights will be saved in the `/Checkpoints` folder created in the base directory, meanwhile the Training metrics are plotted and saved in `/Code/Logs` folder.

#### Test Supervised and Unsupervised Model
* **Input Data:** The path of the (i) last checkpoint, containing the weights of the trained model (`.ckpt`); (ii) the testing dataset, and the base directory path where the `/results` folder will be created for the resulting images. Provide these paths in the main function defined in Test.py starting at line 217.
```bash
    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default="../Group10_p1/Phase2/UNSUPCheckpoints/19model.ckpt",
        help="Path to load latest model from, Default:ModelPath",
    )
    Parser.add_argument(
        "--BasePath",
        dest="BasePath",
        default="../Group10_p1/Phase2/Data/",
        help="Path to load images from, Default:BasePath",
    )
    Parser.add_argument(
        "--DataPath",
        dest="DataPath",
        default="../Group10_p1Phase2/Data/P1Ph2TestSet/Phase2",
        help="Path to load images from, Default:BasePath",
    )
```
* **Output Data:** 
The resulting plots show the histograms and cumulative error distribution of the End-point Error (EPE), the Mean Average Corner Error (MACE), and the Root Mean Squared Erros (RMSE). These are saved in the `/results` folder created in the base directory.

```bash
1. cd Group10_p1/Phase2/Code
2. python3 Test.py
```

#### Panorama Stitching using Supervised and Unsupervised Model
* **Input Data:** The path of (i) a set of image to use for stitching the panorama, the path for (ii) the model's weights (.ckpt), and (iii) whether the model is supervised or unsupervised (sup or unsup). Provide these parameters in the main function defined in Wrapper.py starting at line 271.
```bash

	Parser.add_argument('--BasePath', default='../Group10_p1/Phase2/Data/P1Ph2TestSet/Phase2Pano/tower', help='path to the data at hand')
	Parser.add_argument('--ModelType', default='sup', help='Type of model to use: sup for Supervised, unsup for Unsupervised, Default: sup')

	Parser.add_argument('--CheckPointPath', default='..n/Group10_p1/Phase2/Checkpoints', help='path to the checkpoints folder')

```
* **Output Data:** 
The file outputs the resulting bounding boxes showing the predictions (yellow) and the ground truth (blue), along with the panoramic image, which are saved in the `/pano_results` folder created in the base directory.

```bash
1. cd Group10_p1/Phase2/Code
2. python3 Wrapper.py
```

## References
