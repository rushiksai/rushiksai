import cv2 as cv
import numpy as np
import os

# list of image paths
image_paths = [
    'images/group.jpg',
    'images/no person.jpg',
    'images/lady.jpg'
]

# output directory
output_dir = '/home/rushiksaiii/projects/robot-vision-detector/processed_images/'
os.makedirs(output_dir, exist_ok=True)

# iterate over images
for idx, path in enumerate(image_paths, start=1):
    img = cv.imread(path)
    if img is None:
        print(f"Error loading image: {path}")
        continue

    cv.imshow(f'Original-{idx}', img)

    # 1. Gray conversion
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    cv.imshow(f'Gray-{idx}', gray)
    cv.imwrite(os.path.join(output_dir, f'gray_image_{idx}.jpg'), gray)

    # 2. Gaussian Blur
    blur = cv.GaussianBlur(img, (7,7), cv.BORDER_DEFAULT)
    cv.imshow(f'Blur-{idx}', blur)
    cv.imwrite(os.path.join(output_dir, f'gaussian_blur_{idx}.jpg'), blur)

    # 3. Canny Edge Detection
    canny = cv.Canny(blur, 125, 175)
    cv.imshow(f'Canny-{idx}', canny)
    cv.imwrite(os.path.join(output_dir, f'canny_{idx}.jpg'), canny)

    # 4. Dilation
    dilated = cv.dilate(canny, (3,3), iterations=3)
    cv.imshow(f'Dilated-{idx}', dilated)
    cv.imwrite(os.path.join(output_dir, f'dilated_{idx}.jpg'), dilated)

    # 5. Erosion
    eroded = cv.erode(dilated, (3,3), iterations=2)
    cv.imshow(f'Eroded-{idx}', eroded)
    cv.imwrite(os.path.join(output_dir, f'eroded_{idx}.jpg'), eroded)

    # 6. Resizing (applies only if you want — e.g., second image)
    resized = cv.resize(img, (450,450), interpolation=cv.INTER_AREA)
    cv.imshow(f'Resized-{idx}', resized)
    cv.imwrite(os.path.join(output_dir, f'resized_{idx}.jpg'), resized)

    # 7. Cropping (example only for third image, but can generalize)
    if idx == 3:  # only cropping the last image
        cropped = img[50:200, 200:400]
        cv.imshow(f'Cropped-{idx}', cropped)
        cv.imwrite(os.path.join(output_dir, f'cropped_{idx}.jpg'), cropped)

cv.waitKey(0)
cv.destroyAllWindows()
