import cv2
from skimage.metrics import structural_similarity as ssim

# ===== Đường dẫn ảnh =====
IMG1_PATH = "ui1.jpg"   # thay bằng ảnh UI số 1
IMG2_PATH = "ui3.jpg"   # thay bằng ảnh UI số 2

# ===== Đọc ảnh =====
img1 = cv2.imread(IMG1_PATH)
img2 = cv2.imread(IMG2_PATH)

# Resize ảnh 2 về cùng kích thước với ảnh 1
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# Chuyển sang grayscale
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# ===== Tính SSIM =====
score, diff = ssim(gray1, gray2, full=True)
print("Độ tương đồng (SSIM):", score)

# Chuyển diff về dạng ảnh
diff = (diff * 255).astype("uint8")

# ===== Tìm và highlight vùng khác biệt =====
thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for c in cnts:
    x, y, w, h = cv2.boundingRect(c)
    cv2.rectangle(img1, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.rectangle(img2, (x, y), (x + w, y + h), (0, 0, 255), 2)

# ===== Hiển thị kết quả =====
cv2.imshow("Ảnh 1 - Highlight", img1)
cv2.imshow("Ảnh 2 - Highlight", img2)
cv2.imshow("Ảnh khác biệt (Grayscale)", diff)

cv2.waitKey(0)
cv2.destroyAllWindows()
