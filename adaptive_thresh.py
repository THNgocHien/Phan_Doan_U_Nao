import cv2
import numpy as np


def adaptive_threshold(image, block_size=21, C=-5, mask_brain=True, return_01=True):
    """
    Phân ngưỡng thích ứng cục bộ (Gaussian) trên lát cắt MRI 2D đã tiền xử lý.

    Tham số:
        image      : Ảnh xám 2D kiểu uint8 trong đoạn [0, 255] (từ preprocessing.py).
        block_size : Kích thước cửa sổ cục bộ (bắt buộc là số nguyên lẻ > 1, ví dụ 11, 21, 31, 51).
        C          : Hằng số hiệu chỉnh T(x, y) = mu_local(x, y) - C.
        mask_brain : True để giữ nền ngoài hộp sọ bằng 0 (tránh nhiễu nền khi C <= 0).
        return_01  : True trả về mặt nạ nhị phân 0/1 (khớp metrics.py); False trả về 0/255.
    """
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Đầu vào 'image' phải là ảnh xám 2D kiểu uint8 (từ preprocessing.py).")

    if not isinstance(block_size, int) or block_size <= 1 or block_size % 2 == 0:
        raise ValueError(f"block_size phải là số nguyên lẻ > 1 (giá trị hiện tại: {block_size}).")

    binary = cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C,
    )

    # Giữ sạch nền đen ngoài sọ của ảnh BraTS
    if mask_brain:
        binary[image == 0] = 0

    if return_01:
        return (binary > 0).astype(np.uint8)
    return binary


# ==============================================================================
# CHẠY THỬ GHÉP NỐI TRỰC TIẾP: read_mri.py -> preprocessing.py -> adaptive_thresh.py
# ==============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from read_mri import list_brats_cases, load_best_slice
    from preprocessing import preprocess_pipeline

    cases = list_brats_cases("brats_20_flair")
    case_id, flair_p, seg_p = cases[0]
    raw_slice, gt_2d, z_best, _ = load_best_slice(flair_p, seg_p)

    # Đưa qua pipeline tiền xử lý của Ngọc Hiền
    img_gauss = preprocess_pipeline(raw_slice, filter_method="gaussian")

    # Chạy thử 4 kích thước block_size để kiểm tra khớp nối
    block_sizes = [11, 21, 31, 51]
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    axes[0].imshow(img_gauss, cmap="gray")
    axes[0].set_title(f"{case_id} (z={z_best})")
    axes[0].axis("off")

    for ax, bs in zip(axes[1:], block_sizes):
        mask_01 = adaptive_threshold(img_gauss, block_size=bs, C=-10, mask_brain=True, return_01=True)
        ax.imshow(mask_01, cmap="gray")
        ax.set_title(f"Adaptive (bs={bs}, C=-10)")
        ax.axis("off")

    plt.tight_layout()
    plt.show()