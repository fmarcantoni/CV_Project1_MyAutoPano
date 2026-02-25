#!/usr/bin/evn python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import numpy as np
import cv2
import glob
import argparse
import torch
from Misc.MiscUtils import *
from Misc.DataUtils import *
from Network.Network import HomographyModel
from Network.Network import dataGeneration
from Network.Network import tensorDLT

FOCAL_LENGTH = 800

# Add any python libraries here
def comparison_box(image, corners, color, thickness=2):
	
	corner_points = corners.astype(np.int32).reshape((-1,1,2))
	cv2.polylines(image, [corner_points], isClosed=True, color=color, thickness=thickness)
	return image


# ===============================================================
# Homographies and Panorama Stitching
# ===============================================================


def compute_pairwise_homographies(images, model, device, patch_size=128):
	
	pairwise_H = []

	for i in range(len(images)-1):

		img1 = cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY)
		img2 = cv2.cvtColor(images[i+1], cv2.COLOR_BGR2GRAY)

		img1_t = torch.from_numpy(img1).float().unsqueeze(0)/255.
		img2_t = torch.from_numpy(img2).float().unsqueeze(0)/255.

		img1_t = img1_t.to(device)
		img2_t = img2_t.to(device)

		patch_a, _, _ = dataGeneration(img1_t)
		patch_b, _, _ = dataGeneration(img2_t)

		patch_a = patch_a.unsqueeze(0)
		patch_b = patch_b.unsqueeze(0)

		with torch.no_grad():
			delta = model(patch_a, patch_b)

		H_tensor = tensorDLT(delta, patch_size, device)

		H = H_tensor.squeeze().cpu().numpy()
	
		pairwise_H.append(H)

	return pairwise_H

def compute_global_homographies(pairwise_h, center_idx):
	"""
	Compute global homographies for all images relative to a reference image.
	Pairwise homographies between adjacent images are chained to obtain a common
	coordinate system, allowing all images to be warped into a single panorama frame.

	Input:
		- pairwise_h: List of homographies between consecutive image pairs
		- center_idx: Index of the reference (center) image

	Output:
		- h_global: List of global homographies for all images
	"""
	h_global = [None]*(len(pairwise_h)+1)
	h_global[center_idx] = np.eye(3)
	for i in range(center_idx-1,-1,-1):
		h_global[i] = h_global[i+1] @ pairwise_h[i]
	for i in range(center_idx+1,len(h_global)):
		h_global[i] = h_global[i-1] @ np.linalg.inv(pairwise_h[i-1])
	return h_global

def cylindrical_warp(img, focal_length):
	"""
	Warp an image onto a cylindrical surface to reduce perspective distortion.

	The image is projected onto an imaginary cylinder using the camera focal length,
	which helps align images captured during camera rotation and improves panorama
	stitching for wide fields of view.

	Input:
		- img: Input image
		- focal_length: Camera focal length used for cylindrical projection

	Output:
		- warped: Cylindrically warped image
	"""
	h, w = img.shape[:2]
	K = np.array([[focal_length, 0, w / 2],
				  [0, focal_length, h / 2],
				  [0, 0, 1]])  # Intrinsic matrix

	# Create grid for output
	y_i, x_i = np.indices((h, w))
	x_c = x_i - w / 2
	y_c = y_i - h / 2

	# Inverse Cylindrical Map
	theta = x_c / focal_length
	h_cyl = y_c / focal_length

	x_flat = np.tan(theta) * focal_length
	y_flat = h_cyl * np.sqrt(x_flat**2 + focal_length**2)

	x_map = x_flat + w / 2
	y_map = y_flat + h / 2

	warped = cv2.remap(img, x_map.astype(np.float32), y_map.astype(np.float32),
					   interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
	return warped

def stitch_planar(images, h_global):
	"""
	Warp and blend multiple images into a single planar canvas.
	This function calculates the bounding box of the final panorama by projecting 
	the corners of all images. It then creates a large canvas and uses masks 
	to overlay each warped image onto the base.

	Input:
		- images: List of input images
		- h_global: List of global homographies for each image

	Output:
		- pano: The final stitched panoramic image
	"""
	corners = [cv2.perspectiveTransform(np.float32([[0,0],[img.shape[1]-1,0],[img.shape[1]-1,img.shape[0]-1],[0,img.shape[0]-1]]).reshape(-1,1,2), H) for img,H in zip(images,h_global)]
	all_pts = np.vstack(corners)
	xmin,ymin = np.int32(all_pts.min(axis=0).ravel())
	xmax,ymax = np.int32(all_pts.max(axis=0).ravel())
	t_form = np.array([[1,0,-xmin],[0,1,-ymin],[0,0,1]])
	canvas_w, canvas_h = xmax-xmin, ymax-ymin
	pano = cv2.warpPerspective(images[0],t_form@h_global[0],(canvas_w,canvas_h))
	for i in range(1,len(images)):
		warped_next = cv2.warpPerspective(images[i],t_form@h_global[i],(canvas_w,canvas_h))
		mask = warped_next.sum(axis=2)>0
		pano[mask]=warped_next[mask]
	return pano

def stitch_cylindrical(images,h_global):
	"""
	High-level wrapper to perform cylindrical warping before planar stitching.

	Input:
		- images: List of original raw images
		- h_global: Global homographies calculated for the set
		- focal_length: Focal length for the cylindrical projection

	Output:
		- Final stitched panorama with reduced edge distortion
	"""
	cyl_imgs = [cylindrical_warp(img,FOCAL_LENGTH) for img in images]
	return stitch_planar(cyl_imgs,h_global)

# ===============================================================
# Main
# ===============================================================

def main():

	output_dir = "pano_results"
	if not os.path.exists(output_dir):
		os.makedirs(output_dir)
		print(f"Created directory: {output_dir}")

		
	#Add any Command Line arguments here
	Parser = argparse.ArgumentParser()
	Parser.add_argument('--NumFeatures', default=100, help='Number of best features to extract from each image, Default:100')
	#Parser.add_argument('--ModelPath', default='../Checkpoints/',  help='path to the trained model')
	Parser.add_argument('--BasePath', default='/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/Data/P1Ph2TestSet/Phase2Pano/unity_hall', help='path to the data at hand')
	Parser.add_argument('--ModelType', default='sup', help='Type of model to use: sup for Supervised, unsup for Unsupervised, Default: sup')
	Parser.add_argument('--LoadCheckPoint', type=int, default=1, help='1 = Auto-load latest model, 0 = Use ModelPath if provided')
	Parser.add_argument('--CheckPointPath', default='/Users/pippo/Desktop/Computer Vision/Group10_p1/Phase2/SUPCheckpoints', help='path to the checkpoints folder')

	Args = Parser.parse_args()
	NumFeatures = Args.NumFeatures
	LoadCheckPoint = Args.LoadCheckPoint
	CheckPointPath = Args.CheckPointPath

	if Args.LoadCheckPoint == 1:
		if not os.path.exists(Args.CheckPointPath):
			print(f"Error: Checkpoint folder not found at {os.path.abspath(Args.CheckPointPath)}")
			return

		# Get all .ckpt files
		search_str = os.path.join(Args.CheckPointPath, "*.ckpt")
		list_of_files = glob.glob(search_str)
		
		if not list_of_files:
			print(f"Error: No .ckpt files found in {os.path.abspath(Args.CheckPointPath)}")
			return

		# Sort by modification time 
		latest_file = max(list_of_files, key=os.path.getctime)
		
		# model_full_path is already the full path now
		model_full_path = latest_file
		print(f"Auto-detected latest model: {model_full_path}")
		
	else:
		print("Manual loading not implemented. Please use --LoadCheckPoint 1.")
		return


	print(f"Loading model from {CheckPointPath}...")
	
	if torch.cuda.is_available():
		device = torch.device("cuda")
	elif torch.backends.mps.is_available():
		device = torch.device("mps")
	else:
		device = torch.device("cpu")
	print(f"Using device: {device}")
	
	# Load from checkpoint (this restores weights automatically)
	# model = HomographyModel.load_from_checkpoint(model_full_path)
	model = HomographyModel(hparams={})
	
	try:
		checkpoint = torch.load(model_full_path)

		if 'model_state_dict' in checkpoint:
			model.load_state_dict(checkpoint['model_state_dict'])
		else:
			model.load_state_dict(checkpoint)
			
	except Exception as e:
		print(f"CRITICAL ERROR loading model: {e}")
		return


	model.to(device)
	model.eval()

	"""
	Read a set of images for Panorama stitching
	"""
	search_path = os.path.join(Args.BasePath, "*")
	files = sorted(glob.glob(search_path))
	files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

	if len(files) < 2:
		print(f"Error: Need at least 2 images. Found {len(files)} in {Args.BasePath}")
		return

	"""
	Obtain Homography using Deep Learning Model (Supervised and Unsupervised)
	"""
	for i in range(len(files)):
		img_orig = cv2.imread(files[i], cv2.IMREAD_GRAYSCALE)
		if img_orig is None: continue
		img_orig = cv2.resize(img_orig, (320, 240))
		
	   
		img_tensor = torch.from_numpy(img_orig).float().unsqueeze(0) / 255.0
		img_tensor = img_tensor.to(device)

 
		patch_a, patch_b, gt_delta_tensor = dataGeneration(img_tensor, patch_size=128, perturbation=32)

		# Add batch dimension for inference
		patch_a_batch = patch_a.unsqueeze(0)
		patch_b_batch = patch_b.unsqueeze(0)


		with torch.no_grad():
			pred_delta_tensor = model(patch_a_batch, patch_b_batch)

		gt_delta = gt_delta_tensor.cpu().numpy().reshape(4, 2)
		pred_delta = pred_delta_tensor.cpu().numpy().reshape(4, 2)
		
		# Get Patch A back to color image
		patch_vis = (patch_a.squeeze().cpu().numpy() * 255.0).astype(np.uint8)
		patch_vis = cv2.cvtColor(patch_vis, cv2.COLOR_GRAY2BGR)

		# Create a larger canvas (Padding) so boxes don't get cut off
		margin = 40 
		H_p, W_p, C_p = patch_vis.shape
		canvas = np.zeros((H_p + 2*margin, W_p + 2*margin, C_p), dtype=np.uint8)
		
		# Place Patch A in the center
		canvas[margin:margin+H_p, margin:margin+W_p] = patch_vis

		# Define the Original Square
		patch_size = 128
		original_corners = np.array([
			[0, 0],
			[patch_size, 0],
			[patch_size, patch_size],
			[0, patch_size]
		], dtype=np.float32)

		# Calculate Box Positions shifted by 'margin'
		gt_corners = original_corners + gt_delta + margin
		pred_corners = original_corners + pred_delta + margin

		canvas = comparison_box(canvas, gt_corners, color=(255, 0, 0))	 # Blue = GT
		canvas = comparison_box(canvas, pred_corners, color=(0, 255, 255)) # Yellow = Pred

		# Save
		save_path = os.path.join(output_dir, f"result_{i}.png")
		cv2.imwrite(save_path, canvas)
		print(f"Saved visualization to {save_path}")
		
	"""
	Image Warping + Blending
	Save Panorama output as mypano.png
	"""
	images = [cv2.resize(cv2.imread(f), (320, 240)) for f in files]
	center_idx = center_idx = len(images) // 2
	pairwise_H = compute_pairwise_homographies(images, model, device)
	H_global = compute_global_homographies(pairwise_H, center_idx)
	panorama = stitch_cylindrical(images, H_global)

	pano_path = os.path.join(output_dir, "mypano.png")
	cv2.imwrite(pano_path, panorama)
	print(f"Saved panorama to {pano_path}")



if __name__ == "__main__":
	main()
