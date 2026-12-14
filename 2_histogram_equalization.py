"""
ĐOẠN CODE 2: LÀM RÕ ẢNH MỜ BẰNG HISTOGRAM EQUALIZATION (tự viết)
=================================================================
Các bước:
    1. Đọc ảnh, chuyển sang ảnh xám
    2. Đếm Histogram 256 mức xám       h(k)
    3. Tính PDF                        p(k) = h(k) / N
    4. Tính CDF                        c(k) = p(0) + p(1) + ... + p(k)
    5. Lập bảng ánh xạ LUT             s(k) = round(255 * (c(k) - c_min) / (1 - c_min))
    6. Biến đổi từng pixel             g(x,y) = LUT[f(x,y)]

Cách chạy:
    python 2_histogram_equalization.py anh_mo.jpg
    -> tạo ra anh_mo_HE.png và anh_mo_ket_qua_HE.png
"""
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

L = 256   # số mức xám của ảnh 8-bit


# ------------------------------------------------------------ ĐỌC / GHI ẢNH
def doc_anh_xam(duong_dan):
    """Đọc ảnh và chuyển sang ảnh xám theo Y = 0.299R + 0.587G + 0.114B."""
    buf = np.fromfile(duong_dan, dtype=np.uint8)
    anh_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if anh_bgr is None:
        raise ValueError(f"Không đọc được ảnh: {duong_dan}")
    B, G, R = [anh_bgr[:, :, i].astype(np.float64) for i in range(3)]
    return np.clip(np.round(0.299 * R + 0.587 * G + 0.114 * B), 0, 255).astype(np.uint8)


def luu_anh(duong_dan, anh):
    ok, buf = cv2.imencode(os.path.splitext(duong_dan)[1], anh)
    buf.tofile(duong_dan)


# ------------------------------------------------- CÁC BƯỚC CỦA THUẬT TOÁN
def tinh_histogram(anh):
    """Bước 2: đếm số pixel ở mỗi mức xám 0..255."""
    hist = np.zeros(L, dtype=np.int64)
    for gia_tri in anh.ravel():        # duyệt từng pixel
        hist[gia_tri] += 1
    return hist


def tinh_pdf(hist):
    """Bước 3: xác suất xuất hiện của mỗi mức xám."""
    return hist / hist.sum()


def tinh_cdf(pdf):
    """Bước 4: cộng dồn PDF."""
    cdf = np.zeros(L)
    tong = 0.0
    for k in range(L):
        tong += pdf[k]
        cdf[k] = tong
    return cdf


def tao_lut(cdf):
    """Bước 5: bảng ánh xạ mức xám cũ -> mức xám mới."""
    c_min = cdf[cdf > 0][0]            # CDF tại mức xám nhỏ nhất có trong ảnh
    if c_min >= 1:                     # ảnh chỉ có 1 mức xám -> giữ nguyên
        return np.arange(L, dtype=np.uint8)
    lut = np.round((cdf - c_min) / (1 - c_min) * (L - 1))
    return np.clip(lut, 0, 255).astype(np.uint8)


def bien_doi_anh(anh, lut):
    """Bước 6: thay từng pixel bằng giá trị mới trong LUT."""
    H, W = anh.shape
    anh_moi = np.zeros_like(anh)
    for y in range(H):
        for x in range(W):
            anh_moi[y, x] = lut[anh[y, x]]
    return anh_moi


def histogram_equalization(anh):
    """Ghép các bước lại thành thuật toán hoàn chỉnh."""
    hist = tinh_histogram(anh)
    pdf = tinh_pdf(hist)
    cdf = tinh_cdf(pdf)
    lut = tao_lut(cdf)
    anh_he = bien_doi_anh(anh, lut)
    return anh_he, hist, cdf, lut


# ------------------------------------------------------------- CHƯƠNG TRÌNH
def main():
    duong_dan = sys.argv[1] if len(sys.argv) > 1 else "anh_mau.jpg"
    ten = os.path.splitext(duong_dan)[0]

    anh = doc_anh_xam(duong_dan)
    anh_he, hist, cdf, lut = histogram_equalization(anh)
    hist_he = tinh_histogram(anh_he)
    cdf_he = tinh_cdf(tinh_pdf(hist_he))

    # Chỉ số đánh giá trước / sau
    print(f"{'':22}{'Trước HE':>12}{'Sau HE':>12}")
    print(f"{'Độ sáng trung bình':22}{anh.mean():>12.2f}{anh_he.mean():>12.2f}")
    print(f"{'Độ tương phản (std)':22}{anh.std():>12.2f}{anh_he.std():>12.2f}")
    print(f"{'Dải mức xám':22}{f'{anh.min()}-{anh.max()}':>12}{f'{anh_he.min()}-{anh_he.max()}':>12}")

    # Kiểm chứng với hàm có sẵn của OpenCV
    trung = (anh_he == cv2.equalizeHist(anh)).mean() * 100
    print(f"Tỉ lệ pixel trùng với cv2.equalizeHist: {trung:.2f}%")

    # Lưu ảnh kết quả
    luu_anh(ten + "_HE.png", anh_he)

    # Vẽ hình: ảnh + histogram + CDF trước và sau
    k = np.arange(L)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].imshow(anh, cmap="gray", vmin=0, vmax=255);    ax[0, 0].set_title("Ảnh mờ (đầu vào)")
    ax[1, 0].imshow(anh_he, cmap="gray", vmin=0, vmax=255); ax[1, 0].set_title("Ảnh sau Histogram Equalization")
    ax[0, 0].axis("off"); ax[1, 0].axis("off")

    ax[0, 1].bar(k, hist, width=1, color="steelblue");      ax[0, 1].set_title("Histogram trước HE")
    ax[1, 1].bar(k, hist_he, width=1, color="darkorange");  ax[1, 1].set_title("Histogram sau HE")

    ax[0, 2].plot(k, cdf, color="steelblue", lw=2, label="CDF trước HE")
    ax[0, 2].plot(k, cdf_he, color="darkorange", lw=2, label="CDF sau HE")
    ax[0, 2].set_title("So sánh CDF"); ax[0, 2].legend()
    ax[1, 2].plot(k, lut, color="green", lw=2, label="LUT")
    ax[1, 2].plot(k, k, "k--", lw=1, label="s = k")
    ax[1, 2].set_title("Bảng ánh xạ LUT"); ax[1, 2].legend()
    for a in (ax[0, 1], ax[1, 1], ax[0, 2], ax[1, 2]):
        a.set_xlim(0, 255); a.set_xlabel("Mức xám"); a.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(ten + "_ket_qua_HE.png", dpi=110)
    plt.show()
    print("Đã lưu:", ten + "_HE.png", "và", ten + "_ket_qua_HE.png")


if __name__ == "__main__":
    main()
