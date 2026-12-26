import cv2
import numpy as np

img = np.full((1200, 900, 3), 220, dtype=np.uint8)
cv2.rectangle(img, (120, 150), (700, 980), (255, 255, 255), -1)
cv2.rectangle(img, (260, 260), (620, 760), (60, 60, 60), -1)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
sat = hsv[:, :, 1]
gray_edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 120)
sat_edges = cv2.Canny(cv2.GaussianBlur(sat, (5, 5), 0), 20, 100)
edges = cv2.bitwise_or(gray_edges, sat_edges)
edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print('contours', len(contours))
for i, c in enumerate(contours[:10]):
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    rect = cv2.minAreaRect(c)
    w, h = rect[1]
    print(i, 'area', area, 'lenApprox', len(approx), 'wh', w, h, 'ratio', max(w,h)/min(w,h))
