#!/usr/bin/env python
"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""


# Dependencies:
# opencv, do (pip install opencv-python)
# skimage, do (apt install python-skimage)
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cv2
import sys
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import numpy as np
import time
from torchvision.transforms import ToTensor
import argparse
from Network.Network import HomographyModel
import shutil
import string
import math as m
#from sklearn.metrics import confusion_matrix
from tqdm import tqdm
import torch
from Network.Network import dataGeneration, EPE


# Don't generate pyc codes
sys.dont_write_bytecode = True

def SetupAll():
    ImageSize = (320, 240)
    return ImageSize


def StandardizeInputs(img):
    if img is None:
        print("ERROR: Image not found")
        sys.exit()
    
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(img, (320, 240))
    img = img.astype(np.float32) / 255.0

    return img


def ReadImages(Img):
    """
    Outputs:
    I1Combined - I1 image after any standardization and/or cropping/resizing to ImageSize
    I1 - Original I1 image for visualization purposes only
    """
    I1 = Img

    if I1 is None:
        # OpenCV returns empty list if image is not read!
        print("ERROR: Image I1 cannot be read")
        sys.exit()

    I1S = StandardizeInputs(np.float32(I1))

    I1Combined = np.expand_dims(I1S, axis=0)

    return I1Combined, I1


def MeanAverageCornerError(pred, gt):

    pred = pred.view(-1,4,2)
    gt = gt.view(-1,4,2)

    return torch.mean(torch.norm(pred-gt, dim=2)).item()


def Homography4ptRMSE(pred, gt):
    return torch.sqrt(torch.mean((pred - gt)**2)).item()


def PlotTestResults(metrics_dict, BasePath):
    """
    Plots and saves histograms and Cumulative Error Distributions for 
    EPE, MACE, and RMSE.
    """
    # Create results folder within BasePath
    results_dir = os.path.join(BasePath, "results")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # 1. HISTOGRAMS (Distribution of Errors)
    fig1, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = [('epe', 'End-Point Error (EPE)', '#2ca02c'), 
               ('mace', 'Mean Avg Corner Error (MACE)', '#1f77b4'), 
               ('rmse', 'Root Mean Square Error (RMSE)', '#ff7f0e')]

    for i, (key, title, color) in enumerate(metrics):
        data = np.array(metrics_dict[key])
        axes[i].hist(data, bins=40, color=color, alpha=0.7, edgecolor='black')
        axes[i].axvline(np.mean(data), color='red', linestyle='--', linewidth=2, 
                        label=f'Mean: {np.mean(data):.2f}')
        axes[i].set_title(title, fontsize=14)
        axes[i].set_xlabel('Error (Pixels)')
        axes[i].set_ylabel('Number of Images')
        axes[i].legend()

    plt.tight_layout()
    hist_path = os.path.join(results_dir, "Test_Error_Histograms.png")
    plt.savefig(hist_path, dpi=300)
    
    # 2. CUMULATIVE ERROR DISTRIBUTION (CED)
    plt.figure(figsize=(10, 7))
    for key, title, color in metrics:
        data = np.sort(np.array(metrics_dict[key]))
        # Calculate cumulative fraction of samples
        cumulative_fraction = np.linspace(0, 1, len(data))
        plt.plot(data, cumulative_fraction, label=title, color=color, linewidth=2.5)
    
    plt.title('Cumulative Error Distribution (Model Success Rate)', fontsize=16)
    plt.xlabel('Error Threshold (Pixels)', fontsize=12)
    plt.ylabel('Fraction of Samples (Recall)', fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=12)
    
    # Set x-limit to a reasonable range to see the curve clearly (e.g., 0 to 20 pixels)
    plt.xlim(0, max(np.percentile(metrics_dict['mace'], 95), 10))
    plt.ylim(0, 1.05)
    
    ced_path = os.path.join(results_dir, "CED_Curve.png")
    plt.savefig(ced_path, dpi=300)
    
    print(f"Results saved to: {results_dir}")
    plt.show()

def TestOperation(ModelPath, TestSet):
    """
    Inputs:
    ModelPath - Path to load trained model from
    TestSet - The test dataset
    """
    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print(f"Using device: {device}")

    # Predict output with forward pass, MiniBatchSize for Test is 1
    model = HomographyModel(hparams={})

    CheckPoint = torch.load(ModelPath, map_location=device)
    model.load_state_dict(CheckPoint["model_state_dict"])
    print(
        "Number of parameters in this model are %d " % len(model.state_dict().items())
    )

    # Storage for plotting
    results = {'epe': [], 'mace': [], 'rmse': []}
    model.to(device)
    model.eval()

    for img_path in tqdm(TestSet):

        # Read the image from the path
        img = cv2.imread(img_path)
        if img is None:
            print(f"Skip: Could not read {img_path}")
            continue

        img_standardized = StandardizeInputs(img)

        img_t = torch.from_numpy(img_standardized).float().unsqueeze(0)
        img_t = img_t.to(device)

        patch_a, patch_b, gt = dataGeneration(img_t)

        patch_a = patch_a.unsqueeze(0).to(device)
        patch_b = patch_b.unsqueeze(0).to(device)
        gt = gt.unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model(patch_a, patch_b)
        
        # Calculate metrics (keeping them as individual values for the histogram)
        results['epe'].append(float(EPE(pred, gt)))
        results['mace'].append(float(MeanAverageCornerError(pred, gt)))
        results['rmse'].append(float(Homography4ptRMSE(pred, gt)))

    # Summary Results
    print("\n" + "="*30)
    print("TEST SET RESULTS")
    print("="*30)
    print(f"Mean EPE:  {np.mean(results['epe']):.4f} px")
    print(f"Mean MACE: {np.mean(results['mace']):.4f} px")
    print(f"Mean RMSE: {np.mean(results['rmse']):.4f} px")
    print("="*30)

    return results

def main():
    """
    Inputs:
    None
    Outputs:
    Prints out the confusion matrix with accuracy
    """

    # Parse Command Line arguments
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "--ModelPath",
        dest="ModelPath",
        default="/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/UNSUPCheckpoints/49model.ckpt",
        help="Path to load latest model from, Default:ModelPath",
    )
    Parser.add_argument(
        "--BasePath",
        dest="BasePath",
        default="/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data/",
        help="Path to load images from, Default:BasePath",
    )
    Parser.add_argument(
        "--DataPath",
        dest="DataPath",
        #default="/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data/Train/",
        #default="/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data/Val/",
        default="/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data/P1Ph2TestSet/Phase2",
        help="Path to load images from, Default:BasePath",
    )
    
    Args = Parser.parse_args()
    ModelPath = Args.ModelPath
    BasePath = Args.BasePath
    DataPath = Args.DataPath

    TestSetFiles = glob.glob(os.path.join(DataPath, "*.jpg")) 

    if len(TestSetFiles) == 0:
        print(f"ERROR: No .jpg files found in {DataPath}")
        return

    # Setup all needed parameters including file reading
    ImageSize = SetupAll()
    
    results = TestOperation(ModelPath, TestSetFiles)

    # Plot results
    PlotTestResults(results, BasePath)

if __name__ == "__main__":
    main()
