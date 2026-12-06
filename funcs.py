import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

# Scale to plot in 2nd to 98th percentile with valid imshow pixel limits.
def scale(im):
    im_scale = np.zeros_like(im)
    for i in range(3):
        p2, p98 = np.percentile(im[:, :, i], (2, 98))
        im_scale[:, :, i] = np.clip((im[:, :, i] - p2) / (p98 - p2),0, 1)
    return im_scale

# Normalize/standardize data for PCA and classification.
def normalize(im):
    ys = []
    for i in range(im.shape[2]):
        y = im[:,:,i].flatten()
        s = (y - np.mean(y)) / np.std(y)
        ys.append(s)
    ys = np.column_stack(ys)
    return ys

# Functions to apply the validation formulas
def TP(c, r):
    values = (c == 1) & (r == 1)
    return np.sum(values)
def FP(c, r):
    values = (c == 1) & (r == 0)
    return np.sum(values)
def FN(c, r):
    values = (c == 0) & (r == 1)
    return np.sum(values)

def precision(c, r):
    return TP(c,r)/(TP(c,r)+FP(c,r))

def recall(c, r):
    return TP(c,r)/(TP(c,r)+FN(c,r))

def F1(c,r):
    return 2*precision(c,r)*recall(c,r)/(precision(c,r)+recall(c,r))

def IoU(c,r):
    return TP(c,r)/(TP(c,r)+FP(c,r)+FN(c,r))

def validate(c,r):
    prec = precision(c,r)
    rec = recall(c,r)
    F = F1(c,r)
    I = IoU(c,r)
    print(f'{'Precision:':<12} {prec:.2f}\n{'Recall:':<12} {rec:.2f}\n{'F1:':<12} {F:.2f}\n{'IoU:':<12} {I:.2f}')

def compare(c,r, type, save, name):
    TP = (c == 1) & (r == 1)
    FP = (c == 1) & (r == 0)
    FN = (c == 0) & (r == 1)

    prec = precision(c,r)
    rec = recall(c,r)
    F = F1(c,r)
    I = IoU(c,r)

    fig, ax = plt.subplots(figsize=(8,6), facecolor='white')
    fig.suptitle(f"Results for: {type}", fontsize=16, fontweight='bold')
    ax.set_facecolor('black')
    ax.imshow(np.ma.masked_where(~TP, TP), cmap=ListedColormap(['green']),alpha=1)
    ax.imshow(np.ma.masked_where(~FP, FP),cmap=ListedColormap(['red']),alpha=1)
    ax.imshow(np.ma.masked_where(~FN, FN), cmap=ListedColormap(['white']),alpha=1)
    ax.set_xticks([])
    ax.set_yticks([])
    legend_elements = [
        Patch(facecolor='green', label='TP'),
        Patch(facecolor='red', label='FP'),
        Patch(facecolor='white', label='FN')]
    fig.text(0.5, 0.9,f"Precision: {prec:.2f} | Recall: {rec:.2f} | "f"F1: {F:.2f} | IoU: {I:.2f}",ha='center',fontsize=11)
    ax.legend(handles=legend_elements, loc='upper right',facecolor='black', labelcolor='white', edgecolor='white', fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1)
    if save:
        plt.savefig(f"{name}.png", dpi=200, bbox_inches='tight')
    plt.show()
