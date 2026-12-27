from pathlib import Path
import nibabel as nib
import numpy as np


def list_brats_cases(root_folder):
    """
    Quét toàn bộ thư mục để tìm các cặp (case_id, flair_path, seg_path).
    Tự động bỏ qua các tệp ẩn bắt đầu bằng '._' và chạy được dù thư mục lồng nhau.
    """
    root = Path(root_folder)
    if not root.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root}")

    # Tìm tất cả tệp FLAIR và nhãn SEG (bỏ tệp ẩn macOS)
    flair_files = [
        p for p in root.rglob("*_flair.nii*") if not p.name.startswith("._")
    ]
    seg_files = [
        p for p in root.rglob("*_seg.nii*") if not p.name.startswith("._")
    ]

    # Tạo bảng tra cứu tệp nhãn theo mã ca bệnh (case_id)
    seg_map = {}
    for seg_p in seg_files:
        case_id = seg_p.name.replace("_seg.nii.gz", "").replace("_seg.nii", "")
        seg_map[case_id] = seg_p

    cases = []
    for flair_p in sorted(flair_files):
        case_id = flair_p.name.replace("_flair.nii.gz", "").replace("_flair.nii", "")
        seg_p = seg_map.get(case_id)
        if seg_p is not None:
            cases.append((case_id, flair_p, seg_p))

    if not cases:
        raise FileNotFoundError(f"Không tìm thấy cặp FLAIR + SEG nào trong '{root}'.")
    return cases


def read_mri_volume(flair_path, seg_path=None):
    """
    Đọc khối 3D MRI FLAIR thô (chưa chuẩn hóa [0, 255]) và nhãn Ground Truth (nếu có).
    Trả về: (img_3d, gt_3d_bin, voxel_spacing)
    """
    img_nii = nib.load(str(flair_path))
    img_3d = img_nii.get_fdata()  # Mảng 3D số thực thô để đưa qua preprocessing.py
    voxel_spacing = tuple(float(v) for v in img_nii.header.get_zooms()[:3])  # (dx, dy, dz) mm

    gt_3d_bin = None
    if seg_path is not None:
        gt_nii = nib.load(str(seg_path))
        gt_3d = gt_nii.get_fdata()

        # Kiểm tra toàn vẹn hình học giữa ảnh MRI và nhãn chuẩn
        if img_3d.shape != gt_3d.shape:
            raise ValueError(f"Lệch kích thước shape: ảnh {img_3d.shape} != nhãn {gt_3d.shape}")
        if not np.allclose(img_nii.affine, gt_nii.affine, atol=1e-3):
            raise ValueError("Cảnh báo: Ma trận tọa độ affine giữa ảnh và nhãn không khớp.")

        # Nhị phân hóa nhãn Whole Tumor (gộp nhãn 1, 2, 4 thành 1)
        gt_3d_bin = (gt_3d > 0).astype(np.uint8)

    return img_3d, gt_3d_bin, voxel_spacing


def get_best_axial_slice(img_3d, gt_3d_bin):
    """Chọn lát cắt 2D trục Axial (trục z) có diện tích khối u lớn nhất."""
    tumor_area_per_slice = np.sum(gt_3d_bin, axis=(0, 1))
    z_best = int(np.argmax(tumor_area_per_slice))
    return img_3d[:, :, z_best], gt_3d_bin[:, :, z_best], z_best


def load_best_slice(flair_path, seg_path):
    """
    Hàm gọi gọn cho pipeline chung: đọc ca bệnh và trích sẵn lát 2D u lớn nhất.
    Trả về: (slice_2d_thô, gt_2d_01, z_best, voxel_spacing)
    """
    img_3d, gt_3d_bin, voxel_spacing = read_mri_volume(flair_path, seg_path)
    slice_2d, gt_2d, z_best = get_best_axial_slice(img_3d, gt_3d_bin)
    return slice_2d, gt_2d, z_best, voxel_spacing


# ==============================================================================
# CHẠY KIỂM TRA NHANH KHỚP VỚI BỘ 20 CA BRATS VÀ PREPROCESSING.PY
# ==============================================================================
if __name__ == "__main__":
    cases = list_brats_cases("brats_20_flair")
    print(f"Tìm thấy tổng cộng: {len(cases)} ca hợp lệ trong brats_20_flair.")

    case_id, flair_p, seg_p = cases[0]
    slice_2d, gt_2d, z_best, spacing = load_best_slice(flair_p, seg_p)

    print(f"Ca kiểm thử đầu tiên : {case_id}")
    print(f"Kích thước lát 2D    : {slice_2d.shape}, kiểu dữ liệu: {slice_2d.dtype}")
    print(f"Lát Axial u lớn nhất : z = {z_best}, số pixel u = {int(gt_2d.sum())}")
    print(f"Voxel spacing (mm)   : dx={spacing[0]:.2f}, dy={spacing[1]:.2f}, dz={spacing[2]:.2f}")