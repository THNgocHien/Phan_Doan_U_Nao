import numpy as np
from scipy.ndimage import binary_fill_holes


def fill_holes(mask, return_01=True):
    """
    Lấp các lỗ hổng khép kín bên trong vùng phân đoạn (ví dụ vùng lõi hoại tử
    tối màu nằm lọt trong khối u trên chuỗi xung FLAIR).
    """
    binary = mask > 0
    filled = binary_fill_holes(binary)

    if return_01:
        return filled.astype(np.uint8)
    return filled.astype(np.uint8) * 255