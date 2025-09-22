import cv2
import glob
import os
from skimage.metrics import structural_similarity as ssim

def compare_images(img1_path, img2_path, save_dir="output", show=False):
    """So sánh 2 ảnh và highlight vùng khác biệt"""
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

    # Chuyển diff về dạng ảnh
    diff = (diff * 255).astype("uint8")

    # Tìm contour vùng khác biệt
    thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Vẽ highlight lên ảnh
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(img1, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.rectangle(img2, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # Lưu ảnh kết quả
    name1 = os.path.splitext(os.path.basename(img1_path))[0]
    name2 = os.path.splitext(os.path.basename(img2_path))[0]
    out_path1 = os.path.join(save_dir, f"{name1}_vs_{name2}_1.jpg")
    out_path2 = os.path.join(save_dir, f"{name1}_vs_{name2}_2.jpg")
    out_diff = os.path.join(save_dir, f"{name1}_vs_{name2}_diff.jpg")

    cv2.imwrite(out_path1, img1)
    cv2.imwrite(out_path2, img2)
    cv2.imwrite(out_diff, diff)

    if show:
        cv2.imshow(f"{name1} vs {name2} - 1", img1)
        cv2.imshow(f"{name1} vs {name2} - 2", img2)
        cv2.imshow("Diff", diff)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return score


# ===== Tự động tìm ảnh theo mẫu =====
# ví dụ: ui1a.jpg, ui1b.jpg, ui2a.jpg, ui2b.jpg ...
files_a = sorted(glob.glob("*a.jpg"))
files_b = sorted(glob.glob("*b.jpg"))

# So sánh theo index (ui1a vs ui1b, ui2a vs ui2b, ...)
for f1, f2 in zip(files_a, files_b):
    compare_images(f1, f2, save_dir="output", show=False)
