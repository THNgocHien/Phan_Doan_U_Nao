from collections import deque
import time
import numpy as np


def custom_region_growing(image, seed_point, threshold, connectivity=4, mode="seed"):
    """
    Thuật toán Tăng trưởng vùng từ điểm mầm (Seeded Region Growing) cài đặt bằng
    Python/NumPy thuần sử dụng hàng đợi BFS (collections.deque).

    Tham số:
        image        : Ảnh xám 2D đã tiền xử lý (uint8 trong [0, 255] từ preprocessing.py).
        seed_point   : Tọa độ điểm mầm (y, x) theo quy ước (hàng, cột) của NumPy.
        threshold    : Ngưỡng dung sai mức xám T >= 0.
        connectivity : Chế độ lân cận không gian: 4 (N4) hoặc 8 (N8).
        mode         : Tiêu chí đồng nhất mức xám:
                       - "seed" : |I(y, x) - I_seed| <= T
                       - "mean" : |I(y, x) - mu_region| <= T (cập nhật động O(1))

    Trả về:
        mask         : Mặt nạ nhị phân thô 2D kiểu uint8 (giá trị 0 hoặc 1),
                       chưa qua hậu xử lý lấp lỗ hổng (binary_fill_holes).
    """
    # --- KHỐI 1: KIỂM TRA ĐẦU VÀO VÀ KHỞI TẠO ---
    if image.ndim != 2:
        raise ValueError(f"Ảnh đầu vào phải là mảng 2D, hiện tại: {image.ndim}D.")
    if threshold < 0:
        raise ValueError(f"Ngưỡng dung sai T phải >= 0, hiện tại: {threshold}.")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity chỉ nhận 4 hoặc 8, hiện tại: {connectivity}.")
    if mode not in ("seed", "mean"):
        raise ValueError(f"mode chỉ nhận 'seed' hoặc 'mean', hiện tại: '{mode}'.")

    h, w = image.shape
    y_s, x_s = int(seed_point[0]), int(seed_point[1])

    # Dòng 1 (Thuật toán 1): Kiểm tra điểm mầm có nằm trong khung ảnh H x W hay không
    if not (0 <= y_s < h and 0 <= x_s < w):
        raise ValueError(
            f"Tọa độ điểm mầm (y={y_s}, x={x_s}) nằm ngoài kích thước ảnh ({h}, {w})."
        )

    # Dòng 2: Tạo mặt nạ kết quả M toàn 0 và mảng đánh dấu visited toàn False
    mask = np.zeros((h, w), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=bool)

    # Chọn danh sách bước nhảy lân cận 4 hướng (N4) hoặc 8 hướng (N8)
    if connectivity == 4:
        offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        offsets = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]

    # Dòng 3: Khởi tạo hàng đợi BFS và đánh dấu visited NGAY LÚC đẩy điểm mầm vào
    queue = deque([(y_s, x_s)])
    visited[y_s, x_s] = True

    # Dòng 4: Ép kiểu int để tránh lỗi tràn số âm (underflow) của uint8 trong NumPy
    seed_val = int(image[y_s, x_s])
    region_sum = 0
    region_count = 0

    # --- KHỐI 2: VÒNG LẶP DUYỆT THEO CHIỀU RỘNG (BFS) ---
    while queue:
        # Dòng 6: Rút điểm ảnh ở đầu hàng đợi (FIFO) và ép kiểu int
        y, x = queue.popleft()
        val = int(image[y, x])

        # Dòng 7: Chọn mốc so sánh theo điểm mầm cố định hoặc trung bình vùng động
        if mode == "mean" and region_count > 0:
            ref = region_sum / region_count
        else:
            ref = seed_val

        # --- KHỐI 3: KIỂM TRA TIÊU CHÍ ĐỒNG NHẤT & KẾT NẠP ---
        if abs(val - ref) <= threshold:
            mask[y, x] = 1
            region_sum += val
            region_count += 1

            # --- KHỐI 4: MỜI LÂN CẬN CHƯA DUYỆT VÀO CUỐI HÀNG ĐỢI ---
            for dy, dx in offsets:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))

    return mask


def select_seed_from_gt(gt_mask, image=None):
    """
    Hàm phụ trợ chọn cố định 1 điểm mầm (y, x) nằm trong vùng nhãn Ground Truth
    (dùng khi chạy thực nghiệm tự động quét dải ngưỡng T trên 20 ca BraTS).

    Quy tắc:
        - Nếu có truyền ảnh FLAIR: lọc các pixel u có độ sáng >= trung vị vùng u
          (tránh chấm nhầm vào lõi hoại tử tối màu), rồi lấy pixel gần tâm hình học nhất.
        - Nếu không truyền ảnh: lấy pixel thuộc nhãn gần tâm hình học nhất.
    """
    ys, xs = np.where(gt_mask > 0)
    if ys.size == 0:
        raise ValueError("Mặt nạ Ground Truth rỗng, không có điểm ảnh khối u để chọn mầm.")

    cy, cx = float(np.mean(ys)), float(np.mean(xs))

    if image is not None:
        tumor_vals = image[ys, xs]
        med_val = float(np.median(tumor_vals))
        bright = tumor_vals >= med_val
        if np.any(bright):
            ys_cand, xs_cand = ys[bright], xs[bright]
        else:
            ys_cand, xs_cand = ys, xs
    else:
        ys_cand, xs_cand = ys, xs

    dist_sq = (ys_cand - cy) ** 2 + (xs_cand - cx) ** 2
    best_idx = int(np.argmin(dist_sq))
    return int(ys_cand[best_idx]), int(xs_cand[best_idx])


# ==============================================================================
# KIỂM CHỨNG 2 BƯỚC: (1) MA TRẬN MẪU 5x5 MỤC 3.4  |  (2) CA BRATS THỰC TẾ
# ==============================================================================
if __name__ == "__main__":
    # --- PHẦN 1: KIỂM CHỨNG KHỚP 100% BẢNG CHẠY TAY 5x5 (MỤC 3.4) ---
    sample_5x5 = np.array([
        [40,  45,  50,  42, 38],
        [48, 195, 205, 110, 45],
        [52, 200, 210, 198, 50],
        [46, 120, 190, 115, 44],
        [40,  42,  48,  45, 40],
    ], dtype=np.uint8)

    expected_5x5 = np.array([
        [0, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.uint8)

    test_mask = custom_region_growing(
        sample_5x5, seed_point=(2, 2), threshold=20, connectivity=4, mode="seed"
    )
    assert np.array_equal(test_mask, expected_5x5), "Sai lệch so với bảng chạy tay 5x5!"
    print("[PASS] Kiểm chứng ma trận mẫu 5x5 (Mục 3.4): Khớp 100% (6/25 pixel u).")

    # --- PHẦN 2: CHẠY THỬ NỐI PIPELINE TRÊN CA BRATS ĐẦU TIÊN ---
    import matplotlib.pyplot as plt
    from read_mri import list_brats_cases, load_best_slice
    from preprocessing import preprocess_pipeline

    cases = list_brats_cases("brats_20_flair")
    case_id, flair_p, seg_p = cases[0]
    raw_slice, gt_2d, z_best, _ = load_best_slice(flair_p, seg_p)

    # Tiền xử lý giống chuẩn chung: chuẩn hóa p1-p99 [0, 255] + lọc Gaussian 3x3
    img_proc = preprocess_pipeline(raw_slice, filter_method="gaussian")
    seed_y, seed_x = select_seed_from_gt(gt_2d, img_proc)

    print(f"\n=== KIỂM THỬ REGION GROWING TRÊN {case_id} (z={z_best}) ===")
    print(f"Điểm mầm cố định (y, x) : ({seed_y}, {seed_x}), mức xám = {int(img_proc[seed_y, seed_x])}")
    print(f"Số pixel nhãn chuẩn GT  : {int(gt_2d.sum())}")

    thresholds = [10, 20, 30]
    masks_by_t = {}

    for t in thresholds:
        t0 = time.perf_counter()
        m_rg = custom_region_growing(
            img_proc, (seed_y, seed_x), threshold=t, connectivity=4, mode="seed"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        masks_by_t[t] = m_rg

        # Tính nhanh Dice tại chỗ để quan sát ngay (bản chính sẽ tách sang metrics.py)
        inter = int(np.sum((m_rg == 1) & (gt_2d == 1)))
        denom = int(m_rg.sum() + gt_2d.sum())
        dsc = (2.0 * inter / denom) if denom > 0 else 1.0
        print(f"  T={t:2d} | pixels={int(m_rg.sum()):5d} | DSC={dsc:.4f} | thời gian={elapsed_ms:.2f} ms")

    # Kiểm thử nhanh thêm biến thể 8 hướng và chế độ "mean" tại T=20
    for conn, mode in [(8, "seed"), (4, "mean"), (8, "mean")]:
        t0 = time.perf_counter()
        m_var = custom_region_growing(
            img_proc, (seed_y, seed_x), threshold=20, connectivity=conn, mode=mode
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        inter = int(np.sum((m_var == 1) & (gt_2d == 1)))
        dsc = (2.0 * inter) / (int(m_var.sum() + gt_2d.sum()) + 1e-8)
        print(f"  T=20 ({conn}-hướng, {mode:4s}) | pixels={int(m_var.sum()):5d} | DSC={dsc:.4f} | {elapsed_ms:.2f} ms")

    # Hiển thị so sánh trực quan 4 khung hình
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    axes[0].imshow(img_proc, cmap="gray")
    axes[0].imshow(np.ma.masked_where(gt_2d == 0, gt_2d), cmap="autumn", alpha=0.45)
    axes[0].plot(seed_x, seed_y, "bo", markersize=5, label="Seed")
    axes[0].set_title(f"{case_id} (z={z_best})\nGT + Điểm mầm ({seed_y}, {seed_x})")
    axes[0].axis("off")

    for ax, t in zip(axes[1:], thresholds):
        m_rg = masks_by_t[t]
        ax.imshow(img_proc, cmap="gray")
        ax.imshow(np.ma.masked_where(m_rg == 0, m_rg), cmap="Reds", alpha=0.55, vmin=0, vmax=1)
        ax.plot(seed_x, seed_y, "bo", markersize=4)
        ax.set_title(f"Region Growing T={t}\n({int(m_rg.sum())} px)")
        ax.axis("off")

    plt.tight_layout()
    plt.show()