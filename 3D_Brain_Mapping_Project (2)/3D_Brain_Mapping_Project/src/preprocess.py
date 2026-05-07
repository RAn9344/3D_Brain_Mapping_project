import cv2
import numpy as np
import os

def image_to_pointcloud(img_path, threshold=50):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Image could not be read. Check file format.")

    h, w = img.shape
    points = []

    for x in range(h):
        for y in range(w):
            if img[x, y] > threshold:
                points.append([x, y, img[x, y]])

    return np.array(points)

if __name__ == "__main__":
    os.makedirs("../data/converted_pointcloud", exist_ok=True)

    pts = image_to_pointcloud("../data/raw/sample.jpg")
    np.save("../data/converted_pointcloud/sample.npy", pts)

    print("✅ Point cloud generated successfully!")
