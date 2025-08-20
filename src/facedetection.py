import cv2 as cv

# Load the image and the cascade classifier
img = cv.imread('images/group.jpg') # Ensure 'images/group.jpg' is the correct path to your image
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
haar_cascade = cv.CascadeClassifier('/home/rushiksaiii/projects/opencv-course/Section #3 - Faces/haar_face.xml') # Verify this path is correct

# Detect faces
faces_rect = haar_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)

print(f'Number of faces found = {len(faces_rect)}')

# Iterate through each detected face and draw a rectangle
for (x, y, w, h) in faces_rect:
    # Draw a rectangle around the detected face on the original image
    # (0, 255, 0) is BGR for Green, thickness=2
    cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), thickness=2)

# Save the original image with all detected faces and their bounding boxes
# The path should point to where you want to save the single output image
output_file_path = '/home/rushiksaiii/projects/robot-vision-detector/processed_images/Face_detetction/detected_faces_with_rectangles.jpg'
cv.imwrite(output_file_path, img)
print(f'Saved image with detected faces to: {output_file_path}')


# Display the original image with bounding boxes
cv.imshow('Detected Faces', img)
cv.waitKey(0) # Waits indefinitely until a key is pressed
cv.destroyAllWindows() # Destroys all the opened windows