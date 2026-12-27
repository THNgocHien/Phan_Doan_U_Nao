import tempfile
import time
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import streamlit as st
from PIL import Image

from adaptive_thresh import adaptive_threshold
from metrics import compute_area_mm2, evaluate_segmentation
from postprocessing import fill_holes
from preprocessing import preprocess_pipeline
from read_mri import get_best_axial_slice, list_brats_cases, read_mri_volume
from region_growing import custom_region_growing, select_seed_from_gt


# ==============================================================================
# CÁC HÀM PHỤ TRỢ HIỂN THỊ & ĐỌC DỮ LIỆU
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_nifti_from_bytes(file_bytes, filename):
    """Đọc tệp .nii hoặc .nii.gz từ bộ nhớ tạm (có cache để kéo slider mượt)."""
    suffix = ".nii.gz" if filename.lower().endswith(".nii.gz") else ".nii"
    with tempfile.TemporaryDirectory() as temp_dir:
        file_path = Path(temp_dir) / ("volume" + suffix)
        file_path.write_bytes(file_bytes)
        nii = nib.load(str(file_path))
        data = nii.get_fdata()
        affine = nii.affine
        spacing = tuple(float(v) for v in nii.header.get_zooms()[:3])
    return data, affine, spacing


@st.cache_data(show_spinner=False)
def load_local_brats_case(flair_path_str, seg_path_str):
    """Đọc 1 ca trong thư mục brats_20_flair cục bộ (có cache)."""
    img_3d, gt_3d, spacing = read_mri_volume(flair_path_str, seg_path_str)
    _, _, z_best = get_best_axial_slice(img_3d, gt_3d)
    return img_3d, gt_3d, int(z_best), spacing


def draw_seed_marker(rgb_img, seed_y, seed_x, color=(0, 210, 255)):
    """Vẽ dấu chữ thập + chấm định vị điểm mầm (y, x) trên ảnh RGB."""
    out = rgb_img.copy()
    h, w = out.shape[:2]
    y, x = int(np.clip(seed_y, 0, h - 1)), int(np.clip(seed_x, 0, w - 1))
    cv2.drawMarker(
        out, (x, y), color,
        markerType=cv2.MARKER_CROSS, markerSize=11, thickness=1, line_type=cv2.LINE_AA
    )
    cv2.circle(out, (x, y), 3, color, thickness=-1, lineType=cv2.LINE_AA)
    return out


def create_mask_overlay(gray_u8, mask, color=(235, 45, 45), alpha=0.45,
                        draw_contour=True, seed_pt=None):
    """
    Hàm vẽ lớp phủ mặt nạ màu (Mask Overlay) đè lên ảnh MRI 2D uint8.
    Mặc định phủ màu đỏ cho mặt nạ Region Growing.
    """
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    overlay = rgb.copy()
    binary = (mask > 0).astype(np.uint8)

    if np.any(binary):
        color_layer = np.zeros_like(rgb)
        color_layer[:, :] = color
        mask_bool = binary.astype(bool)
        overlay[mask_bool] = (
            (1.0 - alpha) * rgb[mask_bool].astype(np.float32)
            + alpha * color_layer[mask_bool].astype(np.float32)
        ).astype(np.uint8)

        if draw_contour:
            contours, _ = cv2.findContours(
                binary * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(overlay, contours, -1, color, 1, lineType=cv2.LINE_AA)

    if seed_pt is not None:
        overlay = draw_seed_marker(overlay, seed_pt[0], seed_pt[1])
    return overlay


def suggest_seed_from_adaptive(adaptive_mask, img_u8):
    """Gợi ý điểm mầm (y, x) từ vùng liên thông lớn nhất trong mặt nạ Adaptive."""
    binary = (adaptive_mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        h, w = img_u8.shape
        return h // 2, w // 2
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp_mask = (labels == largest_label).astype(np.uint8)
    return select_seed_from_gt(comp_mask, img_u8)


# ==============================================================================
# CẤU HÌNH TRANG STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Phân đoạn u não MRI — Đề tài 8",
    layout="wide",
)

st.title("Công cụ phân đoạn u não trên ảnh MRI (BraTS FLAIR)")
st.caption(
    "Đề tài 8 • Kết hợp Định ngưỡng thích ứng (Adaptive Thresholding) và "
    "Tăng trưởng vùng tự cài đặt (custom_region_growing — BFS Queue)"
)

# ==============================================================================
# SIDEBAR: 1. NGUỒN DỮ LIỆU MRI
# ==============================================================================
st.sidebar.header("1. Nguồn dữ liệu MRI")

local_cases = []
if Path("brats_20_flair").exists():
    try:
        local_cases = list_brats_cases("brats_20_flair")
    except Exception:
        local_cases = []

source_options = ["Tải tệp từ máy (.nii / .nii.gz / .png)"]
if local_cases:
    source_options.insert(0, "Chọn nhanh từ bộ 20 ca BraTS cục bộ")

data_source = st.sidebar.radio("Cách nạp ảnh:", source_options)

raw_slice = None
gt_slice = None
spacing_2d = (1.0, 1.0)
case_label = ""
z_index = 0

if data_source == "Chọn nhanh từ bộ 20 ca BraTS cục bộ":
    case_names = [c[0] for c in local_cases]
    selected_name = st.sidebar.selectbox("Chọn ca bệnh BraTS 2021:", case_names, index=0)
    case_idx = case_names.index(selected_name)
    case_id, flair_p, seg_p = local_cases[case_idx]

    img_3d, gt_3d, z_best, spacing_3d = load_local_brats_case(str(flair_p), str(seg_p))
    spacing_2d = (spacing_3d[0], spacing_3d[1])

    z_index = st.sidebar.slider(
        f"Chọn lát cắt Axial (z) [u lớn nhất: z={z_best}]",
        min_value=0,
        max_value=img_3d.shape[2] - 1,
        value=z_best,
        key=f"z_local_{case_id}",
    )
    raw_slice = img_3d[:, :, z_index]
    gt_slice = gt_3d[:, :, z_index]
    case_label = f"{case_id} | Lát Axial z = {z_index}"
else:
    uploaded_mri = st.sidebar.file_uploader(
        "Tải ảnh MRI (.nii, .nii.gz hoặc .png)",
        type=["nii", "nii.gz", "png"],
    )
    uploaded_gt = st.sidebar.file_uploader(
        "Tải nhãn Ground Truth (tùy chọn: _seg.nii.gz hoặc .png)",
        type=["nii", "nii.gz", "png"],
    )

    if uploaded_mri is None:
        st.info(
            "Hãy tải lên tệp ảnh MRI (.nii/.nii.gz hoặc .png) ở thanh bên trái, "
            "hoặc chọn nhanh một ca trong thư mục `brats_20_flair` để bắt đầu phân đoạn."
        )
        st.stop()

    mri_name = uploaded_mri.name.lower()
    if "_seg" in mri_name:
        st.warning("Tệp vừa tải có chứa '_seg' — hãy chắc chắn bạn đang chọn tệp ảnh FLAIR làm ảnh đầu vào.")

    if mri_name.endswith(".png"):
        pil_img = Image.open(uploaded_mri).convert("L")
        raw_slice = np.array(pil_img, dtype=np.float32)
        spacing_2d = (1.0, 1.0)
        case_label = f"{uploaded_mri.name} (2D PNG)"

        if uploaded_gt is not None and uploaded_gt.name.lower().endswith(".png"):
            gt_arr = np.array(Image.open(uploaded_gt).convert("L"))
            if gt_arr.shape == raw_slice.shape:
                gt_slice = (gt_arr > 0).astype(np.uint8)
            else:
                st.sidebar.error(f"Lệch kích thước giữa ảnh {raw_slice.shape} và nhãn {gt_arr.shape}.")
    else:
        try:
            img_3d, img_affine, spacing_3d = load_nifti_from_bytes(
                uploaded_mri.getvalue(), uploaded_mri.name
            )
        except Exception as exc:
            st.error(f"Không thể đọc tệp NIfTI MRI: {exc}")
            st.stop()

        if img_3d.ndim != 3:
            st.error(f"Cần khối ảnh MRI 3D, nhưng tệp này có {img_3d.ndim} chiều.")
            st.stop()

        spacing_2d = (spacing_3d[0], spacing_3d[1])
        gt_3d = None
        default_z = img_3d.shape[2] // 2

        if uploaded_gt is not None and not uploaded_gt.name.lower().endswith(".png"):
            try:
                gt_raw, gt_affine, _ = load_nifti_from_bytes(
                    uploaded_gt.getvalue(), uploaded_gt.name
                )
                if gt_raw.shape != img_3d.shape:
                    st.sidebar.error(f"Lệch kích thước shape: ảnh {img_3d.shape} != nhãn {gt_raw.shape}.")
                else:
                    if not np.allclose(img_affine, gt_affine, atol=1e-3):
                        st.sidebar.warning("Cảnh báo: Ma trận tọa độ affine giữa ảnh MRI và nhãn GT không khớp.")
                    gt_3d = (gt_raw > 0).astype(np.uint8)
                    if np.any(gt_3d):
                        _, _, z_best = get_best_axial_slice(img_3d, gt_3d)
                        default_z = int(z_best)
            except Exception as exc:
                st.sidebar.error(f"Không thể đọc tệp nhãn GT: {exc}")

        z_index = st.sidebar.slider(
            "Chọn lát cắt Axial (z)",
            min_value=0,
            max_value=img_3d.shape[2] - 1,
            value=default_z,
            key=f"z_upload_{uploaded_mri.name}",
        )
        raw_slice = img_3d[:, :, z_index]
        if gt_3d is not None:
            gt_slice = gt_3d[:, :, z_index]
        case_label = f"{uploaded_mri.name} | Lát Axial z = {z_index}"

# ==============================================================================
# SIDEBAR: 2. TIỀN XỬ LÝ & ĐỐI CHỨNG ADAPTIVE
# ==============================================================================
st.sidebar.header("2. Tiền xử lý & Đối chứng")
filter_method = st.sidebar.selectbox(
    "Bộ lọc khử nhiễu Rician:",
    options=["gaussian", "median", "none"],
    format_func=lambda m: {
        "gaussian": "Gaussian 3×3 (chuẩn)",
        "median": "Trung vị 3×3",
        "none": "Không lọc",
    }[m],
)
img_proc = preprocess_pipeline(raw_slice, filter_method=filter_method)
h, w = img_proc.shape

with st.sidebar.expander("Cấu hình Adaptive Thresholding (đối chứng ROI)", expanded=False):
    adapt_block = st.slider("blockSize (số lẻ)", min_value=11, max_value=151, value=111, step=2)
    adapt_C = st.slider("Hằng số hiệu chỉnh C", min_value=-40, max_value=20, value=-15, step=1)

adaptive_mask = adaptive_threshold(
    img_proc, block_size=adapt_block, C=adapt_C, mask_brain=True, return_01=True
)

# Khởi tạo tự động điểm mầm khi đổi ca / đổi lát cắt
slice_key = f"{case_label}_{filter_method}"
if st.session_state.get("last_slice_key") != slice_key:
    if gt_slice is not None and np.any(gt_slice > 0):
        def_y, def_x = select_seed_from_gt(gt_slice, img_proc)
    else:
        def_y, def_x = suggest_seed_from_adaptive(adaptive_mask, img_proc)
    st.session_state["seed_y"] = int(np.clip(def_y, 0, h - 1))
    st.session_state["seed_x"] = int(np.clip(def_x, 0, w - 1))
    st.session_state["last_slice_key"] = slice_key

# ==============================================================================
# SIDEBAR: 3. ĐIỀU KHIỂN REGION GROWING & HẬU XỬ LÝ
# ==============================================================================
st.sidebar.header("3. Tăng trưởng vùng (Region Growing)")

col_btn1, col_btn2 = st.sidebar.columns(2)
if col_btn1.button("Gợi ý mầm (GT)", disabled=(gt_slice is None or not np.any(gt_slice > 0))):
    sy_new, sx_new = select_seed_from_gt(gt_slice, img_proc)
    st.session_state["seed_y"] = int(sy_new)
    st.session_state["seed_x"] = int(sx_new)
if col_btn2.button("Gợi ý mầm (Adaptive)"):
    sy_new, sx_new = suggest_seed_from_adaptive(adaptive_mask, img_proc)
    st.session_state["seed_y"] = int(sy_new)
    st.session_state["seed_x"] = int(sx_new)

st.session_state["seed_y"] = int(np.clip(st.session_state.get("seed_y", h // 2), 0, h - 1))
st.session_state["seed_x"] = int(np.clip(st.session_state.get("seed_x", w // 2), 0, w - 1))

seed_y = st.sidebar.slider("Tọa độ dòng y (trục dọc)", 0, h - 1, key="seed_y")
seed_x = st.sidebar.slider("Tọa độ cột x (trục ngang)", 0, w - 1, key="seed_x")
seed_intensity = int(img_proc[seed_y, seed_x])
st.sidebar.caption(f"Điểm mầm hiện tại: **(y={seed_y}, x={seed_x})** | Mức xám $I_{{seed}}$ = **{seed_intensity}**")

threshold_T = st.sidebar.slider(
    "Ngưỡng dung sai mức xám T",
    min_value=0,
    max_value=80,
    value=30,
    step=1,
    help="T tối ưu trên 20 ca BraTS là 30. T nhỏ dễ thiếu vùng, T lớn dễ tràn vùng.",
)

connectivity = st.sidebar.radio(
    "Chế độ lân cận không gian:",
    options=[4, 8],
    format_func=lambda c: "4 hướng (N4 — chuẩn)" if c == 4 else "8 hướng (N8)",
    horizontal=True,
)

rg_mode = st.sidebar.radio(
    "Tiêu chí đồng nhất mức xám:",
    options=["seed", "mean"],
    format_func=lambda m: (
        "Điểm mầm cố định (|I - I_seed| ≤ T)"
        if m == "seed"
        else "Trung bình vùng động (|I - μ_region| ≤ T)"
    ),
)

use_fill_holes = st.sidebar.checkbox("Hậu xử lý lấp lỗ hổng (binary_fill_holes)", value=True)
overlay_alpha = st.sidebar.slider("Độ mờ lớp phủ Mask Overlay", 0.15, 0.85, 0.45, 0.05)

# ==============================================================================
# THỰC THI PIPELINE PHÂN ĐOẠN & ĐO THỜI GIAN
# ==============================================================================
t0 = time.perf_counter()
raw_rg_mask = custom_region_growing(
    img_proc,
    seed_point=(seed_y, seed_x),
    threshold=threshold_T,
    connectivity=connectivity,
    mode=rg_mode,
)
final_mask = fill_holes(raw_rg_mask, return_01=True) if use_fill_holes else raw_rg_mask
elapsed_ms = (time.perf_counter() - t0) * 1000.0

holes_filled_px = int(final_mask.sum()) - int(raw_rg_mask.sum())
pred_area_mm2 = compute_area_mm2(final_mask, spacing_2d)
adapt_area_mm2 = compute_area_mm2(adaptive_mask, spacing_2d)

# ==============================================================================
# BẢNG SCORECARD ĐỊNH LƯỢNG
# ==============================================================================
st.subheader(f"Kết quả phân đoạn — {case_label}")

if gt_slice is not None:
    metrics_res = evaluate_segmentation(final_mask, gt_slice, spacing_2d)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dice (DSC)", f"{metrics_res['dsc']:.4f}")
    c2.metric("Jaccard (IoU)", f"{metrics_res['iou']:.4f}")
    c3.metric(
        "Diện tích dự đoán (2D)",
        f"{metrics_res['pred_area_mm2']:.1f} mm²",
        delta=f"{metrics_res['area_diff_mm2']:+.1f} mm² so với GT",
    )
    c4.metric("Diện tích chuẩn GT (2D)", f"{metrics_res['gt_area_mm2']:.1f} mm²")
    c5.metric("Thời gian chạy (CPU)", f"{elapsed_ms:.2f} ms")

    if metrics_res["gt_area_mm2"] > 0:
        area_ratio = metrics_res["pred_area_mm2"] / metrics_res["gt_area_mm2"]
        if area_ratio < 0.65:
            st.warning(
                f"Cảnh báo thiếu vùng (Under-segmentation): diện tích dự đoán chỉ đạt "
                f"{area_ratio * 100:.1f}% nhãn chuẩn. Thử tăng ngưỡng T hoặc dịch lại điểm mầm."
            )
        elif area_ratio > 1.30:
            st.error(
                f"Cảnh báo tràn vùng (Region Leakage): diện tích dự đoán phình lên "
                f"{area_ratio:.2f} lần nhãn chuẩn. Thử giảm ngưỡng T hoặc chuyển về lân cận N4."
            )
        elif metrics_res["dsc"] >= 0.80:
            st.success(
                f"Phân đoạn đạt mức tốt (DSC = {metrics_res['dsc']:.4f} ≥ 0.80, "
                f"đã lấp {holes_filled_px} pixel lỗ hổng)."
            )
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Diện tích Region Growing (2D)", f"{pred_area_mm2:.1f} mm²")
    c2.metric("Quy đổi diện tích (cm²)", f"{pred_area_mm2 / 100.0:.2f} cm²")
    c3.metric("Diện tích Adaptive đối chứng", f"{adapt_area_mm2:.1f} mm²")
    c4.metric("Thời gian chạy (CPU)", f"{elapsed_ms:.2f} ms")

# ==============================================================================
# HIỂN THỊ SONG SONG 3 KHUNG ẢNH (SIDE-BY-SIDE CHO HÌNH 6)
# ==============================================================================
base_rgb_with_seed = draw_seed_marker(
    cv2.cvtColor(img_proc, cv2.COLOR_GRAY2RGB), seed_y, seed_x
)
rg_overlay_rgb = create_mask_overlay(
    img_proc, final_mask, color=(235, 45, 45), alpha=overlay_alpha,
    draw_contour=True, seed_pt=(seed_y, seed_x)
)

col1, col2, col3 = st.columns(3)

with col1:
    st.image(
        base_rgb_with_seed,
        caption=f"(1) Ảnh FLAIR + Điểm mầm (y={seed_y}, x={seed_x}) | I = {seed_intensity}",
        use_container_width=True,
    )

with col2:
    fill_tag = "có fill_holes" if use_fill_holes else "chưa fill_holes"
    st.image(
        rg_overlay_rgb,
        caption=f"(2) Mask Overlay đỏ — T={threshold_T}, N{connectivity}, {rg_mode} ({fill_tag})",
        use_container_width=True,
    )

with col3:
    if gt_slice is not None:
        gt_overlay_rgb = create_mask_overlay(
            img_proc, gt_slice, color=(40, 190, 95), alpha=0.45,
            draw_contour=True, seed_pt=(seed_y, seed_x)
        )
        st.image(
            gt_overlay_rgb,
            caption=f"(3) Nhãn chuẩn Ground Truth (Whole Tumor: {int(gt_slice.sum())} px)",
            use_container_width=True,
        )
    else:
        adapt_overlay_rgb = create_mask_overlay(
            img_proc, adaptive_mask, color=(240, 155, 30), alpha=0.45,
            draw_contour=False, seed_pt=(seed_y, seed_x)
        )
        st.image(
            adapt_overlay_rgb,
            caption=f"(3) Đối chứng Adaptive (blockSize={adapt_block}, C={adapt_C})",
            use_container_width=True,
        )

with st.expander("Xem thêm mặt nạ đối chứng (Adaptive Thresholding & Otsu)", expanded=False):
    ex1, ex2 = st.columns(2)
    adapt_overlay = create_mask_overlay(
        img_proc, adaptive_mask, color=(240, 155, 30), alpha=0.45, draw_contour=False
    )
    t_otsu, otsu_mask = cv2.threshold(img_proc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_mask[img_proc == 0] = 0
    otsu_overlay = create_mask_overlay(
        img_proc, otsu_mask, color=(90, 140, 240), alpha=0.35, draw_contour=False
    )
    ex1.image(
        adapt_overlay,
        caption=f"Adaptive (blockSize={adapt_block}, C={adapt_C}) | Diện tích: {adapt_area_mm2:.1f} mm²",
        use_container_width=True,
    )
    ex2.image(
        otsu_overlay,
        caption=f"Otsu toàn cục (T={int(t_otsu)}) | Diện tích: {compute_area_mm2(otsu_mask, spacing_2d):.1f} mm²",
        use_container_width=True,
    )

st.caption(
    f"Lưu ý: Diện tích báo cáo tính trên lát cắt Axial 2D đơn lẻ "
    f"(voxel spacing dx = {spacing_2d[0]:.2f} mm, dy = {spacing_2d[1]:.2f} mm), "
    f"không thay thế tổng thể tích 3D (cm³) và cần bác sĩ/nhà Vật lý y khoa kiểm duyệt lâm sàng."
)