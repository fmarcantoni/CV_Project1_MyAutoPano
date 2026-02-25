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
# termcolor, do (pip install termcolor)
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torchvision
#from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from torch.optim import AdamW
from Network.Network import HomographyModel
import cv2
import sys
import os
import numpy as np
import random
import skimage
import PIL
import glob
import random
from skimage import data, exposure, img_as_float
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time
from Misc.MiscUtils import *
from Misc.DataUtils import *
from torchvision.transforms import ToTensor
import argparse
import shutil
import string
from termcolor import colored, cprint
import math as m
from tqdm import tqdm
from Network.Network import LossFn
from Network.Network import dataGeneration
from Network.Network import EPE



def GenerateBatch(BasePath, DirNamesTrain, TrainCoordinates, ImageSize, MiniBatchSize, device):
	"""
	Inputs:
	BasePath - Path to COCO folder without "/" at the end
	DirNamesTrain - Variable with Subfolder paths to train files
	NOTE that Train can be replaced by Val/Test for generating batch corresponding to validation (held-out testing in this case)/testing
	TrainCoordinates - Coordinatess corresponding to Train
	NOTE that TrainCoordinates can be replaced by Val/TestCoordinatess for generating batch corresponding to validation (held-out testing in this case)/testing
	ImageSize - Size of the Image
	MiniBatchSize is the size of the MiniBatch
	Outputs:
	I1Batch - Batch of images
	CoordinatesBatch - Batch of coordinates
	"""
	I1Batch = []
	CoordinatesBatch = []
	PatchABatch = []
	PatchBBatch = []
	GroundTruthBatch = []

	ImageNum = 0
	while ImageNum < MiniBatchSize:
		# Generate random image
		RandIdx = random.randint(0, len(DirNamesTrain) - 1)

		RandImageName = os.path.join(BasePath, DirNamesTrain[RandIdx] + ".jpg")
		
		img = cv2.imread(RandImageName, cv2.IMREAD_GRAYSCALE)
		if img is None: continue

		img_tensor = torch.from_numpy(img).float().unsqueeze(0) / 255.0
		#img_tensor = img_tensor.to(device) 
		try:
			patch_a, patch_b, ground_truth = dataGeneration(img_tensor, patch_size=128, perturbation=32)
			PatchABatch.append(patch_a)
			PatchBBatch.append(patch_b)
			GroundTruthBatch.append(ground_truth)

			ImageNum += 1
		except Exception as e:
			print(f"Error processing image {RandImageName}: {e}")
			continue
	
	PatchA_Batch = torch.stack(PatchABatch).to(device)
	PatchB_Batch = torch.stack(PatchBBatch).to(device)
	GroundTruth_Batch = torch.stack(GroundTruthBatch).to(device)


	return PatchA_Batch, PatchB_Batch, GroundTruth_Batch


def PlotMetrics(LogsPath):
    """
    Reads the TrainingLog.txt and plots Loss and EPE per epoch.
    """
    LogFileName = os.path.join(LogsPath, "TrainingLog.txt")
    
    if not os.path.exists(LogFileName):
        print("Log file not found. Cannot plot.")
        return

    # Load data using pandas for easy grouping
    data = pd.read_csv(LogFileName)
    
    # Calculate average per epoch
    epoch_stats = data.groupby('Epoch').mean().reset_index()

    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epoch_stats['Epoch'], epoch_stats['Loss'], marker='o', color='b', label='Training Loss')
    plt.title('Loss vs. Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # Plot EPE
    plt.subplot(1, 2, 2)
    plt.plot(epoch_stats['Epoch'], epoch_stats['EPE'], marker='s', color='r', label='End-Point Error')
    plt.title('EPE vs. Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('EPE (pixels)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    
    # Save the plot
    PlotSavePath = os.path.join(LogsPath, "TrainingMetrics.png")
    plt.savefig(PlotSavePath)
    print(f"Plots saved to {PlotSavePath}")
    plt.show()

def PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile):
	"""
	Prints all stats with all arguments
	"""
	print("Number of Epochs Training will run for " + str(NumEpochs))
	print("Factor of reduction in training data is " + str(DivTrain))
	print("Mini Batch Size " + str(MiniBatchSize))
	print("Number of Training Images " + str(NumTrainSamples))
	if LatestFile is not None:
		print("Loading latest checkpoint with the name " + LatestFile)


def TrainOperation(
	DirNamesTrain,
	TrainCoordinates,
	NumTrainSamples,
	ImageSize,
	NumEpochs,
	MiniBatchSize,
	SaveCheckPoint,
	CheckPointPath,
	DivTrain,
	LatestFile,
	BasePath,
	LogsPath,
	ModelType,
):
	"""
	Inputs:
	ImgPH is the Input Image placeholder
	DirNamesTrain - Variable with Subfolder paths to train files
	TrainCoordinates - Coordinates corresponding to Train/Test
	NumTrainSamples - length(Train)
	ImageSize - Size of the image
	NumEpochs - Number of passes through the Train data
	MiniBatchSize is the size of the MiniBatch
	SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
	CheckPointPath - Path to save checkpoints/model
	DivTrain - Divide the data by this number for Epoch calculation, use if you have a lot of dataor for debugging code
	LatestFile - Latest checkpointfile to continue training
	BasePath - Path to COCO folder without "/" at the end
	LogsPath - Path to save Tensorboard Logs
		ModelType - Supervised or Unsupervised Model
	Outputs:
	Saves Trained network in CheckPointPath and Logs to LogsPath
	"""

	if torch.cuda.is_available():
		device = torch.device("cuda")
	elif torch.backends.mps.is_available():
		device = torch.device("mps")
	else:
		device = torch.device("cpu")
	print(f"Using device: {device}")

	# Predict output with forward pass
	model = HomographyModel(hparams={})
	model.to(device)

	###############################################
	# Optimizer
	###############################################
	#Optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
	Optimizer = AdamW(model.parameters(), lr=1e-4)

	DecayLR = torch.optim.lr_scheduler.StepLR(Optimizer, step_size=20, gamma=0.9)

	# --- TEXT LOGGING ---
	if not os.path.exists(LogsPath):
		os.makedirs(LogsPath)
	
	LogFileName = os.path.join(LogsPath, "TrainingLog.txt")
	LogFile = open(LogFileName, "a") # Use "a" to append if resuming training
	
	# Write Header if file is empty
	if os.stat(LogFileName).st_size == 0:
		LogFile.write("Epoch,Iteration,Loss,EPE\n")

	# --------------------------------------------------------
	if LatestFile is not None:
		CheckPoint = torch.load(CheckPointPath + LatestFile + ".ckpt", map_location=device)
		# Extract only numbers from the name
		StartEpoch = int("".join(c for c in LatestFile.split("a")[0] if c.isdigit()))
		model.load_state_dict(CheckPoint["model_state_dict"])
		print("Loaded latest checkpoint with the name " + LatestFile + "....")
	else:
		StartEpoch = 0
		print("New model initialized....")

	for Epochs in tqdm(range(StartEpoch, NumEpochs)):
		NumIterationsPerEpoch = int(NumTrainSamples / MiniBatchSize / DivTrain)
		for PerEpochCounter in tqdm(range(NumIterationsPerEpoch)):
			PatchA_Batch, PatchB_Batch, GroundTruth_Batch = GenerateBatch(
				BasePath, DirNamesTrain, TrainCoordinates, ImageSize, MiniBatchSize, device
			)
			PatchA_Batch = PatchA_Batch.to(device)
			PatchB_Batch = PatchB_Batch.to(device)
			GroundTruth_Batch = GroundTruth_Batch.to(device)

			# Predict output with forward pass
			PredicatedCoordinatesBatch = model(PatchA_Batch, PatchB_Batch)
			if ModelType == "sup":
				LossThisBatch = LossFn(PredicatedCoordinatesBatch, PatchA_Batch, PatchB_Batch, GroundTruth_Batch, model_type="sup")
			elif ModelType == "unsup":
				LossThisBatch = LossFn(PredicatedCoordinatesBatch, PatchA_Batch, PatchB_Batch, GroundTruth_Batch, model_type="unsup")
			else:
				print("Model Type not recognized, choose from Sup and Unsup")
				sys.exit()

			Optimizer.zero_grad()
			LossThisBatch.backward()
			Optimizer.step()
			
			with torch.no_grad():
				EPE_ThisBatch = EPE(PredicatedCoordinatesBatch, GroundTruth_Batch)

			
			# --- LOGGING TO TEXT FILE ---
			CurrentIter = Epochs * NumIterationsPerEpoch + PerEpochCounter
			LogFile.write(f"{Epochs},{CurrentIter},{LossThisBatch.item():.6f},{EPE_ThisBatch.item():.6f}\n")
			
			# Flush frequently so you can see progress in the text file in real-time
			if PerEpochCounter % 10 == 0:
				LogFile.flush()
			# ----------------------------
			
			# Save checkpoint every some SaveCheckPoint's iterations
			if PerEpochCounter % SaveCheckPoint == 0:
				# Save the Model learnt in this epoch
				SaveName = (
					CheckPointPath
					+ str(Epochs)
					+ "a"
					+ str(PerEpochCounter)
					+ "model.ckpt"
				)

				torch.save(
					{
						"epoch": Epochs,
						"model_state_dict": model.state_dict(),
						"optimizer_state_dict": Optimizer.state_dict(),
						"loss": LossThisBatch,
					},
					SaveName,
				)
				print("\n" + SaveName + " Model Saved...")
		DecayLR.step()

		# Save model every epoch
		SaveName = CheckPointPath + str(Epochs) + "model.ckpt"
		torch.save(
			{
				"epoch": Epochs,
				"model_state_dict": model.state_dict(),
				"optimizer_state_dict": Optimizer.state_dict(),
				"loss": LossThisBatch,
			},
			SaveName,
		)
		print("\n" + SaveName + " Model Saved...")
	LogFile.close() # Important to close the file stream


def main():
	"""
	Inputs:
	# None
	# Outputs:
	# Runs the Training and testing code based on the Flag
	#"""
	# Parse Command Line arguments
	Parser = argparse.ArgumentParser()
	Parser.add_argument(
		"--BasePath",
		default="/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data",
		help="Base path of images, Default: /Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data",
	)
	Parser.add_argument(
		"--CheckPointPath",
		default="../Checkpoints/",
		help="Path to save Checkpoints, Default: ../Checkpoints/",
	)

	Parser.add_argument(
		"--ModelType",
		default="unsup",
		help="Model type, Supervised or Unsupervised? Choose from Sup and Unsup, Default:Unsup",
	)
	Parser.add_argument(
		"--NumEpochs",
		type=int,
		default=50,
		help="Number of Epochs to Train for, Default:50",
	)
	Parser.add_argument(
		"--DivTrain",
		type=int,
		default=1,
		help="Factor to reduce Train data by per epoch, Default:1",
	)
	Parser.add_argument(
		"--MiniBatchSize",
		type=int,
		default=16,
		help="Size of the MiniBatch to use, Default:1",
	)
	Parser.add_argument(
		"--LoadCheckPoint",
		type=int,
		default=0,
		help="Load Model from latest Checkpoint from CheckPointsPath?, Default:0",
	)
	Parser.add_argument(
		"--LogsPath",
		default="Logs/",
		help="Path to save Logs for Tensorboard, Default=Logs/",
	)

	Args = Parser.parse_args()
	NumEpochs = Args.NumEpochs
	BasePath = Args.BasePath
	DivTrain = float(Args.DivTrain)
	MiniBatchSize = Args.MiniBatchSize
	LoadCheckPoint = Args.LoadCheckPoint
	CheckPointPath = Args.CheckPointPath
	LogsPath = Args.LogsPath
	ModelType = Args.ModelType

	# Setup all needed parameters including file reading
	(
		DirNamesTrain,
		SaveCheckPoint,
		ImageSize,
		NumTrainSamples,
		TrainCoordinates,
		NumClasses,
	) = SetupAll(BasePath, CheckPointPath)

	# Find Latest Checkpoint File
	if LoadCheckPoint == 1:
		LatestFile = FindLatestModel(CheckPointPath)
	else:
		LatestFile = None

	# Pretty print stats
	PrettyPrint(NumEpochs, DivTrain, MiniBatchSize, NumTrainSamples, LatestFile)

	TrainOperation(
		DirNamesTrain,
		TrainCoordinates,
		NumTrainSamples,
		ImageSize,
		NumEpochs,
		MiniBatchSize,
		SaveCheckPoint,
		CheckPointPath,
		DivTrain,
		LatestFile,
		BasePath,
		LogsPath,
		ModelType,
	)

	PlotMetrics(LogsPath)


if __name__ == "__main__":
	main()
