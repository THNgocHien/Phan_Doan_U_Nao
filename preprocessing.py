import glob
import os
import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def normalize_mri_slice(slice_img, low_pct=1.0, high_pct=99.0):
    """
    Chuẩn hóa lát cắt MRI 2D thô về dải [0, 255] kiểu uint8.
    Tính phân vị [low_pct, high_pct] CHỈ trên vùng mô não (> 0)
    để tránh nền đen kéo lệch tương phản.
    """
    brain_mask = slice_img > 0
    non_zero = slice_img[brain_mask]

    if non_zero.size == 0:
        return np.zeros_like(slice_img, dtype=np.uint8), 0.0, 0.0

    p_low, p_high = np.percentile(non_zero, [low_pct, high_pct])

    # Tránh chia cho 0 nếu lát cắt đồng nhất hoàn toàn
    if p_high - p_low < 1e-8:
        return np.zeros_like(slice_img, dtype=np.uint8), float(p_low), float(p_high)

    clipped = np.clip(slice_img, p_low, p_high)
    norm_u8 = ((clipped - p_low) / (p_high - p_low) * 255.0).astype(np.uint8)

    # Giữ nguyên nền ngoài hộp sọ bằng 0
    norm_u8[~brain_mask] = 0
    return norm_u8, float(p_low), float(p_high)


def apply_gaussian_filter(img_u8, ksize=(3, 3), sigma=0):
    """Lọc Gaussian 3x3 giảm nhiễu Rician trên lát cắt MRI."""
    return cv2.GaussianBlur(img_u8, ksize, sigma)


def apply_median_filter(img_u8, ksize=3):
    """Lọc trung vị 3x3 khử nhiễu hạt và giữ biên khối u."""
    return cv2.medianBlur(img_u8, ksize)


def apply_otsu_reference(img_u8):
    """
    Chạy Otsu làm mốc ĐỐI CHỨNG phân ngưỡng toàn cục.
    Lưu ý: BraTS đã tách xương sọ sẵn (skull-stripped), không dùng Otsu để tách sọ.
    """
    thresh_val, otsu_mask = cv2.threshold(
        img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return float(thresh_val), otsu_mask


def preprocess_pipeline(slice_img, filter_method="gaussian"):
    """
    Hàm gọi gọn cho pipeline chung (region_growing.py, adaptive_thresh.py, app.py).
    Đầu vào : slice_img (mảng 2D float thô từ read_mri.py)
    Đầu ra  : ảnh 2D uint8 trong [0, 255] đã chuẩn hóa và khử nhiễu
    """
    img_u8, _, _ = normalize_mri_slice(slice_img)
    if filter_method == "gaussian":
        return apply_gaussian_filter(img_u8, ksize=(3, 3))
    elif filter_method == "median":
        return apply_median_filter(img_u8, ksize=3)
    elif filter_method == "none":
        return img_u8
    else:
        raise ValueError("filter_method chỉ nhận 'gaussian', 'median' hoặc 'none'.")


# ==============================================================================
# CHẠY THỬ TRÊN 1 CA BRATS FLAIR & XUẤT HÌNH 2 CHO BÀI BÁO (MỤC 3.2)
# ==============================================================================
def _find_nifti(folder):
    files = [
        f
        for f in glob.glob(os.path.join(folder, "*.nii*"))
        if not os.path.basename(f).startswith("._")
    ]
    if not files:
        raise FileNotFoundError(f"Không tìm thấy tệp .nii/.nii.gz trong '{folder}'.")
    return sorted(files)[0]


if __name__ == "__main__":
    img_path = _find_nifti("anh_goc")
    gt_path = _find_nifti("nhan_gt")

    # 1. Đọc tệp NIfTI và kiểm tra khớp shape + affine
    img_nii = nib.load(img_path)
    gt_nii = nib.load(gt_path)
    img_3d = img_nii.get_fdata()
    gt_3d = gt_nii.get_fdata()

    same_shape = img_3d.shape == gt_3d.shape
    same_affine = np.allclose(img_nii.affine, gt_nii.affine, atol=1e-3)

    # 2. Nhị phân hóa Ground Truth (Whole Tumor) và chọn lát Axial có u lớn nhất
    gt_3d_bin = (gt_3d > 0).astype(np.uint8)
    z_best = int(np.argmax(np.sum(gt_3d_bin, axis=(0, 1))))

    raw_slice = img_3d[:, :, z_best]
    gt_slice = gt_3d_bin[:, :, z_best]

    # 3. Thực hiện các bước tiền xử lý và đối chứng Otsu
    img_u8, p_low, p_high = normalize_mri_slice(raw_slice, low_pct=1.0, high_pct=99.0)
    img_gauss = apply_gaussian_filter(img_u8, ksize=(3, 3))
    img_median = apply_median_filter(img_u8, ksize=3)
    otsu_t, otsu_mask = apply_otsu_reference(img_gauss)

    # 4. In thông số kiểm chứng ra Terminal (dùng để ghi vào Mục 3.2 bài báo)
    print("\n=== KẾT QUẢ TIỀN XỬ LÝ (MỤC C) ===")
    print(f"Tệp FLAIR              : {os.path.basename(img_path)}")
    print(f"Khớp shape & affine    : shape={img_3d.shape} ({same_shape}), affine={same_affine}")
    print(f"Lát Axial u lớn nhất   : z = {z_best} ({np.sum(gt_slice)} pixel u)")
    print(f"Dải cường độ thô       : min = {raw_slice.min():.1f}, max = {raw_slice.max():.1f}")
    print(f"Phân vị 1%-99% mô não  : p1 = {p_low:.1f}, p99 = {p_high:.1f}")
    print(f"Ngưỡng Otsu đối chứng  : T_otsu = {otsu_t:.1f}")

    # 5. Vẽ và lưu Hình 2 (chuẩn 300 DPI ghép thẳng vào Mục 3.2 bài báo)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=150)

    axes[0].imshow(img_u8, cmap="gray")
    axes[0].set_title(f"(a) FLAIR chuẩn hóa (z={z_best})", fontsize=10.5)

    axes[1].imshow(img_gauss, cmap="gray")
    axes[1].set_title("(b) Lọc Gaussian 3x3", fontsize=10.5)

    axes[2].imshow(img_median, cmap="gray")
    axes[2].set_title("(c) Lọc trung vị 3x3", fontsize=10.5)

    axes[3].imshow(otsu_mask, cmap="gray")
    axes[3].set_title(f"(d) Đối chứng Otsu (T={int(otsu_t)})", fontsize=10.5)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_fig = "Hinh_2_Tien_xu_ly_BraTS_FLAIR.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Đã lưu hình báo cáo    : {out_fig}\n")
    plt.show()