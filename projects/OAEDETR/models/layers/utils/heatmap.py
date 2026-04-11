import numpy as np
import cv2
def gaussian_radius(det_size, min_overlap=0.7):
    height, width = det_size

    a1  = 1
    b1  = (height + width)
    c1  = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1  = (b1 + sq1) / 2

    a2  = 4
    b2  = 2 * (height + width)
    c2  = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2  = (b2 + sq2) / 2

    a3  = 4 * min_overlap
    b3  = -2 * min_overlap * (height + width)
    c3  = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3  = (b3 + sq3) / 2
    return min(r1, r2, r3)


def gaussian2D(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1,-n:n+1]

    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h

def draw_umich_gaussian(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6)
    
    x, y = int(center[0]), int(center[1])

    height, width = heatmap.shape[0:2]
        
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap  = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0: # TODO debug
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap


def generate_full_heatmap(image_shape, bboxes, downsample_ratio=1, min_overlap=0.7):
    """
    Generate heatmap on the original image size based on the bounding boxes.
    
    Parameters:
        image (ndarray): Original image on which heatmap will be generated.
        bboxes (list of tuples): List of bounding boxes, where each bbox is (x_min, y_min, x_max, y_max).
        downsample_ratio (int): Downsample ratio (1 means no downsampling).
        min_overlap (float): Minimum IoU overlap used for Gaussian radius computation.
        
    Returns:
        ndarray: Heatmap of the same size as the original image.
    """
    # Initialize an empty heatmap with the same size as the original image
    heatmap = np.zeros((image_shape[0], image_shape[1]), dtype=np.float32)

    for bbox in bboxes:
        # Calculate center and size of the bbox
        x_min, y_min, x_max, y_max = bbox
        center_x = (x_min + x_max) / 2 / downsample_ratio
        center_y = (y_min + y_max) / 2 / downsample_ratio
        width = (x_max - x_min) / downsample_ratio
        height = (y_max - y_min) / downsample_ratio

        # Calculate radius
        radius = int(gaussian_radius((height, width), min_overlap))
        center = (int(center_x), int(center_y))

        # Draw Gaussian on the heatmap
        heatmap = draw_umich_gaussian(heatmap, center, radius)
    
    # Normalize the heatmap to [0, 255] for better visualization
    # heatmap = np.clip(heatmap, 0, 1)    
    return heatmap