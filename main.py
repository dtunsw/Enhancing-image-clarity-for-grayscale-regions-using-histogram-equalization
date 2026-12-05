import cv2
import matplotlib.pyplot as plt
import numpy as np

#READ IMAGE
img = cv2.imread("example.png")
if img is None:
    print ("no image exist!")
    exit()
# Tách 3 kênh, đổi sang số thực để tránh tràn số
B = img[:, :, 0].astype(np.float64)
G = img[:, :, 1].astype(np.float64)
R = img[:, :, 2].astype(np.float64)

# Công thức BT.601
gray = 0.299 * R + 0.587 * G + 0.114 * B

# Làm tròn, đưa về kiểu uint8 (0..255)
gray = np.round(gray).clip(0, 255).astype(np.uint8)

# Kiểm tra với hàm có sẵn của OpenCV
gray_cv = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("Sai khác lớn nhất:", np.abs(gray.astype(int) - gray_cv.astype(int)).max())
# Kết quả mong đợi: 0 hoặc 1 (do cách làm tròn) -> code đúng