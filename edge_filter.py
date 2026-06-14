import cv2
import os

# load image
image_path = "input.jpg"

if not os.path.exists(image_path):
    print(f"File not found: {image_path}")
    exit()

img = cv2.imread(image_path)

if img is None:
    print("Couldn't read the image.")
    exit()

print(f"Loaded: {image_path} | shape: {img.shape}")

# go grayscale first — edge detection works on single channel
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# --- blurring / smoothing (noise removal) ---

# gaussian blur — soft smoothing, good before edge detection
gaussian = cv2.GaussianBlur(img, (5, 5), 0)

# median blur — good for salt & pepper noise
median = cv2.medianBlur(img, 5)

# bilateral filter — smoothes but keeps edges sharp
bilateral = cv2.bilateralFilter(img, 9, 75, 75)

cv2.imwrite("output_gaussian_blur.jpg", gaussian)
cv2.imwrite("output_median_blur.jpg", median)
cv2.imwrite("output_bilateral.jpg", bilateral)

print("Applied and saved: gaussian, median, bilateral blurs.")

# --- edge detection ---

# canny edge detection (most popular)
# low and high thresholds — edges between these get picked up
edges_canny = cv2.Canny(gray, 50, 150)

cv2.imwrite("output_canny_edges.jpg", edges_canny)

print("Canny edge detection done.")

# sobel — finds gradients in x and y directions
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)  # horizontal edges
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)  # vertical edges

# take absolute values and convert back to 8-bit
sobel_x = cv2.convertScaleAbs(sobel_x)
sobel_y = cv2.convertScaleAbs(sobel_y)

# combine both directions
sobel_combined = cv2.addWeighted(sobel_x, 0.5, sobel_y, 0.5, 0)

cv2.imwrite("output_sobel_x.jpg", sobel_x)
cv2.imwrite("output_sobel_y.jpg", sobel_y)
cv2.imwrite("output_sobel_combined.jpg", sobel_combined)

print("Sobel edge detection done (x, y, combined).")

# laplacian — second order derivative, sharp edges
laplacian = cv2.Laplacian(gray, cv2.CV_64F)
laplacian = cv2.convertScaleAbs(laplacian)

cv2.imwrite("output_laplacian.jpg", laplacian)

print("Laplacian edge detection done.")

# --- interactive trackbar demo (uncomment to play around) ---
# this opens a window with sliders to tweak canny thresholds live

def nothing(x):
    pass

# cv2.namedWindow("Canny Tuner")
# cv2.createTrackbar("Low", "Canny Tuner", 50, 255, nothing)
# cv2.createTrackbar("High", "Canny Tuner", 150, 255, nothing)

# print("Move the sliders to tune Canny. Press ESC to exit.")

# while True:
#     low = cv2.getTrackbarPos("Low", "Canny Tuner")
#     high = cv2.getTrackbarPos("High", "Canny Tuner")
#     tuned = cv2.Canny(gray, low, high)
#     cv2.imshow("Canny Tuner", tuned)

#     if cv2.waitKey(1) & 0xFF == 27:  # ESC key
#         break

# cv2.destroyAllWindows()

print("Done.")
