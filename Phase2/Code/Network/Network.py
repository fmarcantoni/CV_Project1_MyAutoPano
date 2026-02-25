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

import torch.nn as nn
import sys
import torch
import numpy as np
import torch.nn.functional as F
import kornia  # You can use this to get the transform and warp in this project
import kornia.geometry.transform as kt
import pytorch_lightning as pl


# Don't generate pyc codes
sys.dont_write_bytecode = True

def dataGeneration(image, patch_size=128, perturbation=32):
    """
    Generate training data for homography estimation.
    Input: image is a Tensor (C, H, W) on the correct device.
    """
    channels, height, width = image.shape
    
    # Define margins
    x_min = perturbation
    x_max = width - patch_size - perturbation
    y_min = perturbation
    y_max = height - patch_size - perturbation

    # Safe random crop
    if x_max <= x_min or y_max <= y_min:
        x = (width - patch_size) // 2
        y = (height - patch_size) // 2
    else:
        x = np.random.randint(x_min, x_max)
        y = np.random.randint(y_min, y_max)

    # Define corners (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
    corners = torch.tensor([
        [x, y],
        [x + patch_size, y],
        [x + patch_size, y + patch_size],
        [x, y + patch_size]
    ], dtype=torch.float32, device=image.device)

    # Generate random perturbations
    perturbations = torch.randint(-perturbation, perturbation + 1, (4, 2), 
                                  dtype=torch.float32, device=image.device)
    
    corners_p = corners + perturbations

    # Compute Homography
    h_matrix = kt.get_perspective_transform(
        corners.unsqueeze(0), 
        corners_p.unsqueeze(0)
    )
    
    # Warp Image using Kornia
    h_matrix_inv = torch.inverse(h_matrix)
    image_batch = image.unsqueeze(0)
    
    warped_image_batch = kt.warp_perspective(
        image_batch, 
        h_matrix_inv, 
        dsize=(height, width),
        mode='bilinear', 
        padding_mode='reflection'
    )
    warped_image = warped_image_batch.squeeze(0)

    # Extract Patches
    patch_a = image[:, y:y + patch_size, x:x + patch_size]
    patch_b = warped_image[:, y:y + patch_size, x:x + patch_size]
    
    gt_delta = perturbations.view(-1)

    return patch_a, patch_b, gt_delta

# ===============================
# Tensor DLT
# ===============================
def tensorDLT(delta, patch_size, device):

    batch_size = delta.shape[0]

    corners = torch.tensor([
        [0,0],
        [patch_size,0],
        [patch_size,patch_size],
        [0,patch_size]
    ], dtype=torch.float32, device=device)

    corners = corners.unsqueeze(0).repeat(batch_size,1,1)

    delta = delta.view(batch_size,4,2)
    perturbed = corners + delta

    H = kt.get_perspective_transform(corners, perturbed)

    return H

# ===============================
# Spatial Transformer Layer
# ===============================
def spatial_transform(patch_a, patch_size, H, device):

    # --- Step 1: Normalized Inverse Computation H_inv_tilde
    # M maps normalized coordinates [-1, 1] back to pixel coordinates [0, W] 
    M = torch.tensor([[patch_size/2.0, 0, patch_size/2.0],
                    [0, patch_size/2.0, patch_size/2.0],
                    [0, 0, 1]], dtype=torch.float32, device=device)
    M_inv = torch.inverse(M)
    
    # H_tilde_inv = M^-1 * H^-1 * M
    H_inv = torch.inverse(H)
    H_tilde_inv = M_inv @ H_inv @ M

    # --- Step 2 & 3: Kornia’s warp_perspective handles both Parameterized Sampling Grid Generator (PSGG) functionality and Differentiable Sampling (DS).

    B, C, Ht, Wt = patch_a.shape

    return kt.warp_perspective(
        patch_a,
        H_tilde_inv,
        dsize=(Ht,Wt),
        mode='bilinear',
        padding_mode='zeros'
    )

# ===============================
# Loss Functions
# ===============================

def EPE(delta_pred, delta_gt):
    
    difference = delta_pred - delta_gt
    diff_squared = difference ** 2
    diff_squared_reshaped = diff_squared.view(-1, 4, 2)

    #sum over x and y for each corner
    sum_squared = torch.sum(diff_squared_reshaped, dim=2)

    #sqrt to get Euclidean distance for each corner
    euclidean_dist = torch.sqrt(sum_squared)

    #mean over 4 corners
    epe = torch.mean(euclidean_dist)
    return epe


def LossFn(delta, patch_a, patch_b, gt, model_type="sup"):
    ###############################################
    
    if model_type=="sup":
        return EPE(delta, gt)
    elif model_type == "unsup":
        # Unsupervised Photometric Loss
        patch_size = patch_b.shape[-1] 
        H = tensorDLT(delta, patch_size, delta.device)
        warped = spatial_transform(patch_a, patch_size, H, delta.device)
        # 4. Photometric Loss: L1 distance between warped image and target
        return nn.L1Loss()(warped, patch_b)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


class Net(nn.Module):
    def __init__(self):
        """
        Inputs:
        InputSize - Size of the Input
        OutputSize - Size of the Output
        """
        super().__init__()
        
        # Helper function to create a convolutional block, followed by Batch Normalization, and ReLU function
        def conv_block(in_f, out_f):
            return nn.Sequential(
                nn.Conv2d(in_f, out_f, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_f),
                nn.ReLU(inplace=True)
            )
        
        # --- Feature Extraction
        self.features = nn.Sequential(
            conv_block(2, 64), conv_block(64, 64), nn.MaxPool2d(2),
            conv_block(64, 64), conv_block(64, 64), nn.MaxPool2d(2),
            conv_block(64, 128), conv_block(128, 128), nn.MaxPool2d(2),
            conv_block(128, 128), conv_block(128, 128), nn.MaxPool2d(2)
        )

        self.dropout = nn.Dropout(0.5)
        self.flatten_size = 128 * 8 * 8 

        self.regressor = nn.Sequential(
            nn.Linear(self.flatten_size, 1024),
            nn.ReLU(inplace=True),
            self.dropout,
            nn.Linear(1024, 8)
        )

    
    def forward(self, xa, xb):
        """
        Input:
        xa is a MiniBatch of the image a
        xb is a MiniBatch of the image b
        Outputs:
        out - output of the network
        """
        out = torch.cat((xa, xb), dim=1)
        out = self.features(out)
        out = out.view(out.size(0), -1)
        out = self.regressor(out)
        return out


class HomographyModel(pl.LightningModule):
    def __init__(self, hparams):
        super(HomographyModel, self).__init__()
        #self.hparams = hparams
        self.save_hyperparameters(hparams)
        self.model = Net()

    def forward(self, a, b):
        return self.model(a, b)

    def training_step(self, batch, batch_idx):
        patch_a, patch_b, corners, gt = batch
        delta = self.model(patch_a, patch_b)
        loss = LossFn(delta, patch_a, patch_b, gt, corners)
        logs = {"loss": loss}
        return {"loss": loss, "log": logs}

    def validation_step(self, batch, batch_idx):
        img_a, patch_a, patch_b, corners, gt = batch
        delta = self.model(patch_a, patch_b)
        loss = LossFn(delta, img_a, patch_b, gt, corners)
        return {"val_loss": loss}

    def validation_epoch_end(self, outputs):
        avg_loss = torch.stack([x["val_loss"] for x in outputs]).mean()
        logs = {"val_loss": avg_loss}
        return {"avg_val_loss": avg_loss, "log": logs}
