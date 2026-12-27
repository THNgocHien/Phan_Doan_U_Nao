import numpy as np


def _to_bool_mask(mask):
    """Chuẩn hóa mọi mặt nạ (0/1, 0/255 hoặc bool) về mảng nhị phân True/False."""
    if mask.ndim != 2:
        raise ValueError(f"Mặt nạ phải là mảng 2D, hiện tại: {mask.ndim}D.")
    return mask > 0


def dice_score(pred_mask, gt_mask):
    """
    Tính chỉ số tương đồng Dice (DSC):
        DSC(P, G) = 2 * |P ∩ G| / (|P| + |G|)
    Chống lỗi chia cho 0: nếu cả hai mặt nạ đều rỗng -> trả về 1.0.
    """
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)

    if pred.shape != gt.shape:
        raise ValueError(f"Kích thước không khớp: pred={pred.shape}, gt={gt.shape}.")

    intersection = int(np.logical_and(pred, gt).sum())
    total = int(pred.sum() + gt.sum())

    if total == 0:
        return 1.0
    return (2.0 * intersection) / total


def iou_score(pred_mask, gt_mask):
    """
    Tính chỉ số Jaccard (IoU - Intersection over Union):
        IoU(P, G) = |P ∩ G| / |P ∪ G|
    Chống lỗi chia cho 0: nếu hợp hai mặt nạ bằng 0 -> trả về 1.0.
    """
    pred = _to_bool_mask(pred_mask)
    gt = _to_bool_mask(gt_mask)

    if pred.shape != gt.shape:
        raise ValueError(f"Kích thước không khớp: pred={pred.shape}, gt={gt.shape}.")

    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())

    if union == 0:
        return 1.0
    return intersection / union


def compute_area_mm2(mask, voxel_spacing=(1.0, 1.0)):
    """
    Tính diện tích tổn thương trên lát cắt 2D theo đơn vị mm²:
        A_2D = N_pixel * dx * dy
    (Trên dữ liệu BraTS đẳng hướng 1 x 1 x 1 mm³, dx = dy = 1.0 mm).
    """
    binary = _to_bool_mask(mask)
    dx, dy = float(voxel_spacing[0]), float(voxel_spacing[1])
    return float(binary.sum()) * dx * dy


def evaluate_segmentation(pred_mask, gt_mask, voxel_spacing=(1.0, 1.0)):
    """
    Hàm tổng hợp dùng chung cho chạy batch 20 ca và Scorecard trên Streamlit.
    """
    dsc = dice_score(pred_mask, gt_mask)
    iou = iou_score(pred_mask, gt_mask)

    pred_px = int(_to_bool_mask(pred_mask).sum())
    gt_px = int(_to_bool_mask(gt_mask).sum())

    pred_area = compute_area_mm2(pred_mask, voxel_spacing)
    gt_area = compute_area_mm2(gt_mask, voxel_spacing)

    return {
        "dsc": dsc,
        "iou": iou,
        "pred_pixels": pred_px,
        "gt_pixels": gt_px,
        "pred_area_mm2": pred_area,
        "gt_area_mm2": gt_area,
        "pred_area_cm2": pred_area / 100.0,
        "gt_area_cm2": gt_area / 100.0,
        "area_diff_mm2": pred_area - gt_area,
    }


# ==============================================================================
# KIỂM CHỨNG 2 BƯỚC: (1) TEST NGOẠI LỆ  |  (2) FULL PIPELINE TRƯỚC/SAU FILL HOLES
# ==============================================================================
if __name__ == "__main__":
    # --- PHẦN 1: KIỂM CHỨNG CÔNG THỨC & TRƯỜNG HỢP NGOẠI LỆ (CHIA CHO 0, 0/255) ---
    empty = np.zeros((10, 10), dtype=np.uint8)
    box_a = np.zeros((10, 10), dtype=np.uint8)
    box_a[2:6, 2:6] = 1          # 16 pixel
    box_b = np.zeros((10, 10), dtype=np.uint8)
    box_b[4:8, 4:8] = 1          # 16 pixel, giao nhau 4 pixel -> DSC = 8/32 = 0.25

    assert dice_score(empty, empty) == 1.0
    assert iou_score(empty, empty) == 1.0
    assert dice_score(empty, box_a) == 0.0
    assert dice_score(box_a * 255, box_a) == 1.0
    assert abs(dice_score(box_a, box_b) - 0.25) < 1e-9
    assert abs(iou_score(box_a, box_b) - (4.0 / 28.0)) < 1e-9
    assert compute_area_mm2(box_a, (1.0, 1.0)) == 16.0
    print("[PASS] Kiểm chứng công thức DSC, IoU, chống chia 0 và diện tích mm²: Đạt 100%.")

    # --- PHẦN 2: CHẠY NỐI FULL PIPELINE TRÊN BraTS2021_00000 (TRƯỚC vs. SAU FILL HOLES) ---
    from read_mri import list_brats_cases, load_best_slice
    from preprocessing import preprocess_pipeline
    from region_growing import custom_region_growing, select_seed_from_gt
    from postprocessing import fill_holes

    cases = list_brats_cases("brats_20_flair")
    case_id, flair_p, seg_p = cases[0]
    raw_slice, gt_2d, z_best, spacing = load_best_slice(flair_p, seg_p)

    img_proc = preprocess_pipeline(raw_slice, filter_method="gaussian")
    seed_pt = select_seed_from_gt(gt_2d, img_proc)

    print(f"\n=== ĐỐI CHỨNG TRƯỚC & SAU binary_fill_holes TRÊN {case_id} (z={z_best}) ===")
    print(f"Voxel spacing (dx, dy): ({spacing[0]:.1f}, {spacing[1]:.1f}) mm | Diện tích GT: {compute_area_mm2(gt_2d, spacing):.1f} mm²")

    for t in [20, 30]:
        raw_mask = custom_region_growing(img_proc, seed_pt, threshold=t, connectivity=4, mode="seed")
        filled_mask = fill_holes(raw_mask)

        m_raw = evaluate_segmentation(raw_mask, gt_2d, spacing)
        m_fill = evaluate_segmentation(filled_mask, gt_2d, spacing)

        print(f"\nNgưỡng T = {t}:")
        print(f"  Trước fill_holes : DSC = {m_raw['dsc']:.4f} | IoU = {m_raw['iou']:.4f} | Diện tích = {m_raw['pred_area_mm2']:.1f} mm²")
        print(f"  Sau   fill_holes : DSC = {m_fill['dsc']:.4f} | IoU = {m_fill['iou']:.4f} | Diện tích = {m_fill['pred_area_mm2']:.1f} mm²")
        print(f"  Chênh lệch DSC   : +{m_fill['dsc'] - m_raw['dsc']:.4f} (lấp thêm {m_fill['pred_pixels'] - m_raw['pred_pixels']} pixel lỗ hổng)")