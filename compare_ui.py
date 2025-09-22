import cv2
import glob
import os
from skimage.metrics import structural_similarity as ssim


def resize_for_display(img, max_height=800):
    """Resize ảnh để chiều cao <= max_height (giữ tỉ lệ)"""
    h, w = img.shape[:2]
    if h > max_height:
        scale = max_height / h
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def compare_images(img1_path, img2_path, save_dir="output", show=False):
    """So sánh 2 ảnh UI, highlight sự khác biệt"""

    os.makedirs(save_dir, exist_ok=True)

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        print(f"❌ Không đọc được ảnh: {img1_path}, {img2_path}")
        return None

    # Resize ảnh 2 về cùng kích thước ảnh 1
    img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    # Chuyển sang grayscale
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Tính SSIM
    score, diff = ssim(gray1, gray2, full=True)
    print(f"[{os.path.basename(img1_path)} vs {os.path.basename(img2_path)}] SSIM: {score:.4f}")

    diff = (diff * 255).astype("uint8")

    # Tìm contour vùng khác biệt
    thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w > 10 and h > 10:
            cv2.rectangle(img1, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.rectangle(img2, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # Lưu ảnh kết quả
    name1 = os.path.splitext(os.path.basename(img1_path))[0]
    name2 = os.path.splitext(os.path.basename(img2_path))[0]
    cv2.imwrite(os.path.join(save_dir, f"{name1}_vs_{name2}_1.jpg"), img1)
    cv2.imwrite(os.path.join(save_dir, f"{name1}_vs_{name2}_2.jpg"), img2)
    cv2.imwrite(os.path.join(save_dir, f"{name1}_vs_{name2}_diff.jpg"), diff)

    # Hiển thị (resize cho vừa màn hình laptop)
    if show:
        img1_show = resize_for_display(img1, max_height=800)
        img2_show = resize_for_display(img2, max_height=800)
        diff_show = resize_for_display(diff, max_height=800)

        cv2.imshow(f"{name1} vs {name2} - 1", img1_show)
        cv2.imshow(f"{name1} vs {name2} - 2", img2_show)
        cv2.imshow("Diff", diff_show)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return score


# ===== Tự động tìm ảnh =====
files_a = sorted(glob.glob("*a.jpg"))
files_b = sorted(glob.glob("*b.jpg"))

for f1, f2 in zip(files_a, files_b):
    compare_images(f1, f2, save_dir="output", show=True)
