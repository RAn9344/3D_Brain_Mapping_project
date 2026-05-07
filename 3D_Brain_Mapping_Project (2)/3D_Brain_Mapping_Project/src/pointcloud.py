import numpy as np
import matplotlib.pyplot as plt
import cv2

# ---------- Load original image ----------
img_path = "../data/raw/sample.jpg"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# ---------- Load point cloud ----------
pts = np.load("../data/converted_pointcloud/sample.npy")

x = pts[:, 0]
y = pts[:, 1]
z = pts[:, 2]

# ---------- Create figure ----------
fig = plt.figure(figsize=(14, 6))

# ===== LEFT: Original Image =====
ax1 = fig.add_subplot(1, 2, 1)
ax1.imshow(img, cmap="gray")
ax1.set_title("Original Brain Image (2D)")
ax1.axis("off")

# ===== RIGHT: 3D Point Cloud =====
ax2 = fig.add_subplot(1, 2, 2, projection="3d")

sc = ax2.scatter(
    x, y, z,
    c=z,              # depth / intensity based color
    cmap="viridis",
    s=1,
    alpha=0.8
)

ax2.set_title("3D Brain Point Cloud")
ax2.set_xlabel("X axis")
ax2.set_ylabel("Y axis")
ax2.set_zlabel("Intensity / Depth")

ax2.view_init(elev=25, azim=135)
plt.colorbar(sc, ax=ax2, shrink=0.6, label="Pixel Intensity")

plt.tight_layout()
plt.show()
