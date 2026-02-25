#!/usr/bin/env python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute

Group10: Filippo Marcantoni & Prahladh Raja
"""

import numpy as np
import cv2
from scipy.spatial.distance import cdist
import argparse
import os
import glob

# ===============================================================
# SETTINGS
# ===============================================================

CORNER_METHOD = "shi-tomasi"		# "harris" or "shi-tomasi"
STITCH_METHOD = "cylindrical"   # basic | planar | cylindrical
NUM_BEST_CORNERS = 750
FOCAL_LENGTH = 800			  # For cylindrical projection
RANSAC_MAX_NUM_ITER = 2000
RANSAC_TAU = 5.0
PATCH_SIZE = 41

# OVERLAP REJECTION THRESHOLDS
MIN_MATCHES = 50
MIN_INLIERS = 25
MIN_INLIER_RATIO = 0.20

# ===============================================================
# 1. Corner Detection
# ===============================================================

def cornerDetection(img, method=CORNER_METHOD):
	"""
	Detect corner features in an image using either the Harris or Shi-Tomasi corner detector.
	The function converts the input image to grayscale and computes corner responses based on the selected detection method.

	Input:
		- img: Input color image
		- method: Corner detection method ("harris" or "shi-tomasi")

	Output:
		- response: Corner Score Image
	"""
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	if method == "harris":
		gray_f = np.float32(gray)
		response = cv2.cornerHarris(gray_f, 2, 3, 0.04)
		return response
	else:
		# Shi-Tomasi
		corners = cv2.goodFeaturesToTrack(gray, maxCorners=5000, qualityLevel=0.01, minDistance=2)
		response = np.zeros_like(gray, dtype=np.float32)
		if corners is None:
			return img
		corners = np.int32(corners)
		return np.int32(corners).reshape(-1, 2)

# ===============================================================
# 2. Adaptive Non-Maximal Suppression (ANMS)
# ===============================================================

def anms(img, n_best_corners=NUM_BEST_CORNERS):
	"""
	Perform Adaptive Non-Maximal Suppression (ANMS) to obtain well-distributed keypoints.

	Input:
		- img: img to detect corner score
		- n_best_corners: Number of strongest corners to retain

	Output:
		- corners: Array of selected corner coordinates after ANMS
	"""
	gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	c_img = cv2.cornerHarris(gray_img, 2, 3, 0.04)

	local_maxima = cornerDetection(img)
	best_corners = []

	for i in range(len(local_maxima)):
		xi, yi = local_maxima[i]
		corner_dist = float('inf')
		for j in range(len(local_maxima)):
			xj, yj = local_maxima[j]
			if c_img[yj, xj] > c_img[yi, xi]:
				euclidean_dist = np.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)
				if euclidean_dist < corner_dist:
					corner_dist = euclidean_dist

		best_corners.append((corner_dist, xi, yi))
	best_corners.sort(key=lambda x: x[0], reverse=True)

	result = [(x, y) for (_, x, y) in best_corners[:n_best_corners]]

	return np.array(result)

# ===============================================================
# 3. Feature Descriptor
# ===============================================================

def feature_descriptor(img, feature_points, patch_size=PATCH_SIZE):
	"""
	Extract feature descriptors for each keypoint using local image patches.
	For every detected keypoint, a 41x41 image patch is extracted, Gaussian blurred,
	downsampled to 8x8, and normalized to form a 64-dimensional feature descriptor.

	Input:
		- img: Input color image
		- feature_points: Keypoints obtained after corner detection and ANMS
		- patch_size: The size of the patch to extract

	Output:
		- descriptors: Array of normalized 64-dimensional feature vectors, one per keypoint
	"""
	gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	half_patch_size = int(patch_size/2)
	descriptors = []
	padded_img = np.pad(gray_img, ((half_patch_size, half_patch_size), (half_patch_size, half_patch_size)), mode='constant')
	for x,y in feature_points:
		xp, yp = x+half_patch_size, y+half_patch_size
		patch = padded_img[yp-half_patch_size:yp+half_patch_size+1, xp-half_patch_size:xp+half_patch_size+1]
		blur = cv2.GaussianBlur(patch, (5,5), 0)
		sub_sample = cv2.resize(blur, (8,8), interpolation=cv2.INTER_AREA)
		vector = sub_sample.flatten().astype(np.float32)
		norm_vector = (vector - np.mean(vector)) / (np.std(vector)+1e-7)
		descriptors.append(norm_vector)
	return np.array(descriptors)

# ===============================================================
# 4. Feature Matching
# ===============================================================

def feature_matching(features1, features2, ratio=0.7):
	"""
	Match feature descriptors between two images computing Sum of Squared Differences (SSD) between descriptors of the two images.
	Matches are retained using the ratio test between the best and second-best matches to reject ambiguous correspondences.	
	
	Input:
		- features1: Feature from the first image
		- features2: Feature from the second image
		- ratio: Threshold for Lowe's ratio test

	Output:
		- matches: List of matched feature index pairs between the two images
	"""
	feature_dist = cdist(features1, features2, metric='sqeuclidean')
	feature_matches = []

	for i in range(len(features1)):
		distance1 = feature_dist[i]

		distance_sorted = np.argsort(distance1)
		match1 = distance_sorted[0]
		match2 = distance_sorted[1]

		best_distance = distance1[match1]
		best_distance2 = distance1[match2]

		if best_distance < ratio * best_distance2:
			feature_matches.append([i, match1])

	# feature match indexes
	return np.array(feature_matches)

# ===============================================================
# 5. RANSAC to estimate Robust Homography
# ===============================================================

def compute_homography(source_pts,dest_pts):
	"""
	Compute the homography matrix using the Direct Linear Transform (DLT) method. 
	This function estimates a 3x3 projective transformation that maps corresponding points from the source image to the destination image.

	Input:
		- source_pts: Coordinates of points in the source image
		- dest_pts: Corresponding coordinates of points in the destination image

	Output:
		- H: A 3x3 homography matrix that transforms points from the source image into the destination image coordinate system.
	"""
	matrix = []

	for i in range(len(source_pts)):
		x1, y1 = source_pts[i][0], source_pts[i][1]
		x2, y2 = dest_pts[i][0], dest_pts[i][1]

		# using Direct Linear Transform (DLT)
		# row 1 for x'
		matrix.append([-x1, -y1, -1, 0, 0, 0, x1 * x2, y1 * x2, x2])

		# row2 for y'
		matrix.append([0, 0, 0, -x1, -y1, -1, x1 * y2, y1 * y2, y2])
	matrix = np.array(matrix)

	_, _, vh = np.linalg.svd(matrix)
	homography = vh[-1, :].reshape(3, 3)
	homography = homography / homography[2, 2]

	return homography

def ransac(matches, source_pts, dest_pts, tau=RANSAC_TAU, max_iterations=RANSAC_MAX_NUM_ITER):
	"""
	Estimate a robust homography using the Random Sample Consensus (RANSAC) algorithm.

	RANSAC (Random Sample Consensus) repeatedly samples minimal point sets to
	compute candidate homographies and evaluates them against all feature matches.
	The homography that produces the largest set of inliers is selected as the
	final robust transformation.

	Input:
		- matches: Array of matched feature index pairs
		- source_pts: Feature coordinates from the source image
		- tau: Maximum reprojection error to consider a point an inlier
		- max_iterations: Number of RANSAC iterations

	Output:
		- best_homography: Estimated 3x3 homography matrix on all inliers computed by SSD(dest_pts, H*source_pts) < threshold, 
			where H is the homorgraphy matrix computed for those set of points.
		- best_inliers: inliers for visualization
	"""
	
	"""RANSAC to find robust homography in presence of outliers."""
	num_matches = len(matches)

	# -------------------------------------------------
	# Early rejection: not enough correspondences
	# -------------------------------------------------
	if num_matches < MIN_MATCHES:
		print("  [RANSAC] Rejected: too few matches")
		return None, None, False
	
	source_matches = matches[:, 0]
	dest_matches = matches[:, 1]

	source_points = source_pts[source_matches]
	dest_points = dest_pts[dest_matches]
	source_points_reshaped = source_points.reshape(-1, 1, 2).astype(np.float32)

	max_inliers = 0
	best_inliers = None
	best_homography = None

	for _ in range(max_iterations):
		random_pairs = np.random.choice(num_matches, 4, replace=False)
		curr_source = source_points[random_pairs]
		curr_dest = dest_points[random_pairs]

		curr_homography = compute_homography(curr_source, curr_dest)
		# project points
		projected_points = cv2.perspectiveTransform(source_points_reshaped, curr_homography)
		# reshape back to compare with destination points
		projected_points2 = projected_points.reshape(-1, 2)

		# error calculation using sum of squared differences: SSD(p′i,Hpi)<τ
		diff = dest_points - projected_points2
		errors = np.sum(diff**2, axis=1)

		# inlier count
		inliers = errors < tau
		num_inliers = np.sum(inliers)
		if num_inliers > max_inliers:
			max_inliers = num_inliers
			best_inliers = inliers
			best_homography = curr_homography

	# -------------------------------------------------
	# Overlap verification
	# -------------------------------------------------
	if best_inliers is None:
		print("  [RANSAC] Rejected: no consensus")
		return None, None, False

	inlier_ratio = max_inliers / num_matches

	if max_inliers < MIN_INLIERS or inlier_ratio <= MIN_INLIER_RATIO:
		print(f"  [RANSAC] Rejected: weak overlap "
			  f"(inliers={max_inliers}, ratio={inlier_ratio:.2f})")
		return None, None, False

	print(f"  [RANSAC] Accepted: {max_inliers} inliers "
		  f"({inlier_ratio:.2%})")

	return best_homography, best_inliers, True

# ===============================================================
# 6. Blending Images
# ===============================================================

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

def stitch_basic(images):
	"""
	Utilizes OpenCV's built-in Stitcher class for an automated result.

	This is used primarily as a baseline comparison for the custom implementation.

	Input:
		- images: List of input images to stitch

	Output:
		- pano: Resulting panorama from the cv2.Stitcher API
	"""
	stitcher = cv2.Stitcher_create()
	_, pano = stitcher.stitch(images)
	return pano

# ===============================================================
# Main
# ===============================================================

def main():
	# Add any Command Line arguments here
	parser = argparse.ArgumentParser()
	parser.add_argument('--path', default='../Data/Train/CustomSet1', help='Path to folder containing images')

	args = parser.parse_args()

	"""
	Read a set of images for Panorama stitching
	"""
	search_path = os.path.join(args.path, "*")
	files = sorted(glob.glob(search_path))
	files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

	if len(files) < 2:
		print(f"Error: Need at least 2 images. Found {len(files)} in {args.path}")
		return

	print(f"Loading {len(files)} images from {args.path}...")
	original_images = [cv2.imread(f) for f in files]

	# 1. Create a directory for intermediate steps to keep things clean
	os.makedirs("results", exist_ok=True)

	# Flag to validate if stitching is possible.
	validated = True

	# 2. Cylindrical Warp
	# Use first image width as estimate for focal length
	if STITCH_METHOD != "basic":
		f = original_images[0].shape[1]
		print(f"Applying Cylindrical Warp (f={f})...")
		images = [cylindrical_warp(img, f) for img in original_images]
	else:
		images = original_images

	all_best_corners = []
	all_features = []

	print("Step 1-3: Processing individual image features...")
	for i, img in enumerate(images):
		"""
		Corner Detection
		Save Corner detection output as corners.png
		"""
		print("Step 1: Corner Detection...")
		raw_corners = cornerDetection(img)
		vis_corners = img.copy()
		for (x, y) in raw_corners:
			cv2.circle(vis_corners, (x, y), 3, (0, 0, 255), -1)
		cv2.imwrite(f"results/corners_img{i}.png", vis_corners)
		print(f"Saved 'corners_img{i}.png'")

		"""
		Perform ANMS: Adaptive Non-Maximal Suppression
		Save ANMS output as anms.png
		"""
		print("Step 2: Adaptive Non-Maximal Suppression (ANMS)...")

		best_corners = anms(img, n_best_corners=NUM_BEST_CORNERS)
		all_best_corners.append(best_corners)
		
		vis_anms = img.copy()
		for (x, y) in best_corners:
			cv2.circle(vis_anms, (x, y), 3, (0, 255, 0), -1)
		cv2.imwrite(f"results/anms_img{i}.png", vis_anms)

		print(f"Saved 'anms_img{i}.png'")

		"""
		Feature Descriptors
		Save Feature Descriptor output as FD.png
		"""
		print("Step 3: Feature Descriptors...")
		feats = feature_descriptor(img, best_corners)
		all_features.append(feats)
		# Note: FD visualization is usually just the ANMS points 
		# as descriptors are high-dimensional vectors.
		cv2.imwrite(f"results/FD_img{i}.png", vis_anms)
		print(f"Saved 'FD_img{i}.png'")

	# 2. Match consecutive pairs and save visualizations
	pairwise_H = []

	for i in range(len(images) - 1):
		imgA, imgB = images[i], images[i+1]
		cornersA, cornersB = all_best_corners[i], all_best_corners[i+1]
		featsA, featsB = all_features[i], all_features[i+1]

		"""
		Feature Matching
		Save Feature Matching output as matching.png
		"""
		print("Step 4: Feature Matching...")
		matches_idx = feature_matching(featsA, featsB, ratio=0.7)
		
		# Visualize Matching
		kps1 = [cv2.KeyPoint(float(x), float(y), 1) for (x, y) in cornersA]
		kps2 = [cv2.KeyPoint(float(x), float(y), 1) for (x, y) in cornersB]
		dmatches = [cv2.DMatch(_m[0], _m[1], 0) for _m in matches_idx]
		
		vis_matching = cv2.drawMatches(imgA, kps1, imgB, kps2, dmatches, None,
									   flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
		cv2.imwrite(f"results/matching_{i}_to_{i+1}.png", vis_matching)
		print(f"Saved 'matching_{i}_to_{i+1}.png'")
		
		"""
		Refine: RANSAC, Estimate Homography
		"""
		print("Step 5: RANSAC (Verifying first pair)...")
		h_pair, inliers, valid = ransac(matches_idx, cornersA, cornersB, tau=RANSAC_TAU, max_iterations=RANSAC_MAX_NUM_ITER)
		
		if valid and h_pair is not None:
			# 1. Filter the matches to keep only inliers for visualization
			# inlier_mask is a boolean array; we convert it to a list of DMatch objects
			inlier_matches = [cv2.DMatch(_m[0], _m[1], 0) for idx, _m in enumerate(matches_idx) if inliers[idx]]
			
			# 2. Print stats
			print(f"  - Total Matches: {len(matches_idx)}")
			print(f"  - RANSAC Inliers: {len(inlier_matches)}")
			print(f"  - Inlier Ratio: {len(inlier_matches)/len(matches_idx):.2%}")

			# 3. Draw only the verified matches
			kps1 = [cv2.KeyPoint(float(x), float(y), 1) for (x, y) in cornersA]
			kps2 = [cv2.KeyPoint(float(x), float(y), 1) for (x, y) in cornersB]
			
			vis_ransac = cv2.drawMatches(imgA, kps1, imgB, kps2, inlier_matches, None,
										flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
			
			cv2.imwrite(f"results/ransac_matching_{i}_to_{i+1}.png", vis_ransac)
			print(f"Saved 'ransac_matching_{i}_to_{i+1}.png'")
			pairwise_H.append(h_pair)
		else:
			print(f"Warning: RANSAC failed for pair {i}")
			validated = False
			break

	"""
	Image Warping + Blending
	Save Panorama output as mypano.png
	"""
	# Stitching only if the set was validated by RANSAC
	if validated:
		print("Step 6: Stitching Full Panorama...")

		# compute global homographies
		center_idx = len(images) // 2
		h_global = compute_global_homographies(pairwise_H, center_idx)

		# Stitching
		if STITCH_METHOD=="basic":
			panorama = stitch_basic(images)
		elif STITCH_METHOD=="planar":
			panorama = stitch_planar(images,h_global)
		elif STITCH_METHOD=="cylindrical":
			panorama = stitch_cylindrical(images,h_global)
		else:
			raise ValueError("Method must be basic|planar|cylindrical")

		cv2.imwrite("results/mypano.png", panorama)
		print(f"Success! Final panorama saved as 'mypano.png'")
	else:
		print("PANORAMA NOT FEASIBLE: Could't stitch the full panorama due to mismatch of images.")

if __name__ == "__main__":
	main()