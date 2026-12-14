"""
ĐOẠN CODE 1: CHUYỂN ẢNH RGB SANG GRAYSCALE (tự viết)
=====================================================
Công thức độ chói ITU-R BT.601:
    Y = 0.299*R + 0.587*G + 0.114*B

Cách chạy:
    python 1_rgb_to_grayscale.py anh_mau.jpg
    -> tạo ra anh_mau_gray.png và anh_mau_so_sanh_gray.png
"""
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def doc_anh(duong_dan):
    """Đọc ảnh màu bằng OpenCV (đọc được cả đường dẫn có dấu tiếng Việt)."""
    buf = np.fromfile(duong_dan, dtype=np.uint8)
    anh_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if anh_bgr is None:
        raise ValueError(f"Không đọc được ảnh: {duong_dan}")
    return cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2RGB)   # OpenCV đọc BGR -> đổi sang RGB


def luu_anh(duong_dan, anh):
    """Ghi ảnh ra file (hỗ trợ đường dẫn có dấu)."""
    ok, buf = cv2.imencode(os.path.splitext(duong_dan)[1], anh)
    buf.tofile(duong_dan)


def rgb_sang_gray(anh_rgb):
    """Chuyển RGB -> Grayscale, tính trên từng pixel."""
    anh = anh_rgb.astype(np.float64)           # đổi sang số thực để nhân không bị tràn
    R = anh[:, :, 0]
    G = anh[:, :, 1]
    B = anh[:, :, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B      # trọng số theo độ nhạy mắt người
    Y = np.round(Y)
    Y = np.clip(Y, 0, 255)                     # giới hạn trong 0..255
    return Y.astype(np.uint8)                  # ảnh xám 8-bit


def main():
    duong_dan = sys.argv[1] if len(sys.argv) > 1 else "anh_mau.jpg"
    ten = os.path.splitext(duong_dan)[0]

    # 1. Đọc ảnh
    anh_rgb = doc_anh(duong_dan)
    H, W, C = anh_rgb.shape
    print(f"Ảnh gốc   : {W}x{H}, {C} kênh màu, kiểu {anh_rgb.dtype}, "
          f"pixel {anh_rgb.min()}..{anh_rgb.max()}")

    # 2. Chuyển sang ảnh xám
    anh_gray = rgb_sang_gray(anh_rgb)
    print(f"Ảnh xám   : {anh_gray.shape[1]}x{anh_gray.shape[0]}, 1 kênh, "
          f"pixel {anh_gray.min()}..{anh_gray.max()}, trung bình {anh_gray.mean():.2f}")

    # 3. Kiểm chứng với hàm có sẵn của OpenCV
    anh_cv = cv2.cvtColor(anh_rgb, cv2.COLOR_RGB2GRAY)
    sai_khac = np.abs(anh_gray.astype(int) - anh_cv.astype(int)).max()
    print(f"Sai khác lớn nhất so với cv2.cvtColor: {sai_khac} mức xám")

    # 4. Lưu kết quả
    luu_anh(ten + "_gray.png", anh_gray)

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    ax[0].imshow(anh_rgb);                                ax[0].set_title("Ảnh gốc RGB")
    ax[1].imshow(anh_gray, cmap="gray", vmin=0, vmax=255); ax[1].set_title("Ảnh Grayscale")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(ten + "_so_sanh_gray.png", dpi=110)
    plt.show()
    print("Đã lưu:", ten + "_gray.png", "và", ten + "_so_sanh_gray.png")


if __name__ == "__main__":
    main()
