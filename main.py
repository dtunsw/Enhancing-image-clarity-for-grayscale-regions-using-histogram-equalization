import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# 1. ĐỌC ẢNH
# ==============================

img = cv2.imread("input.jpg")

if img is None:
    print("Khong doc duoc anh!")
    exit()

# OpenCV đọc ảnh theo BGR
# Chuyển sang RGB để hiển thị đúng bằng matplotlib
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ==============================
# 2. RGB -> GRAYSCALE
# ==============================

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

height, width = gray.shape
total_pixels = height * width

print("Kich thuoc anh:", width, "x", height)
print("Tong so pixel:", total_pixels)

# ==============================
# 3. TÍNH HISTOGRAM
# ==============================

hist = np.zeros(256, dtype=np.int64)

for i in range(height):
    for j in range(width):
        pixel_value = gray[i, j]
        hist[pixel_value] += 1

# ==============================
# 4. TÍNH PDF
# ==============================

pdf = hist / total_pixels

# ==============================
# 5. TÍNH CDF
# ==============================

cdf = np.zeros(256, dtype=np.float64)

cdf[0] = pdf[0]

for i in range(1, 256):
    cdf[i] = cdf[i - 1] + pdf[i]

# ==============================
# 6. TẠO LUT
# ==============================

lut = np.round(255 * cdf).astype(np.uint8)

# ==============================
# 7. HISTOGRAM EQUALIZATION
# ==============================

equalized = np.zeros_like(gray)

for i in range(height):
    for j in range(width):
        old_pixel = gray[i, j]
        equalized[i, j] = lut[old_pixel]

# ==============================
# 8. HISTOGRAM ẢNH SAU XỬ LÝ
# ==============================

hist_equalized = np.zeros(256, dtype=np.int64)

for i in range(height):
    for j in range(width):
        pixel_value = equalized[i, j]
        hist_equalized[pixel_value] += 1

# ==============================
# 9. HIỂN THỊ KẾT QUẢ
# ==============================

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray", vmin=0, vmax=255)
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.bar(range(256), hist, width=1)
plt.title("Original Histogram")
plt.xlabel("Gray Level")
plt.ylabel("Number of Pixels")

plt.subplot(2, 2, 3)
plt.imshow(equalized, cmap="gray", vmin=0, vmax=255)
plt.title("Histogram Equalized")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.bar(range(256), hist_equalized, width=1)
plt.title("Equalized Histogram")
plt.xlabel("Gray Level")
plt.ylabel("Number of Pixels")

plt.tight_layout()
plt.show()

# ==============================
# 10. LƯU KẾT QUẢ
# ==============================

cv2.imwrite("output_equalized.jpg", equalized)

print("Da luu anh: output_equalized.jpg")
