import cv2 as cv
import numpy as np

img1=cv.imread('images/group.jpg')
cv.imshow('image-1', img1)
img2=cv.imread('images/no person.jpg')
cv.imshow('image-2', img2)
img3=cv.imread('images/lady.jpg')
cv.imshow('image-3', img3)

#conversion into gray scale
gray = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
cv.imshow('gRAY', gray)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/gray_image.jpg', gray)

#conversition of image to blur
blur = cv.GaussianBlur(img1, (7,7), cv.BORDER_DEFAULT)
cv.imshow('Blured image',blur)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/GausianBlur.jpg',blur)
#edgecascade image
canny = cv.Canny(blur, 125, 175) #can also pass original img
cv.imshow('Canny edges', canny)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/cannyimg.jpg',canny)
#Dilating image
dilated = cv.dilate(canny, (3,3), iterations=3)
cv.imshow('dilated image', dilated)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/dilated.jpg',dilated)

#eroting the image
eroded = cv.erode(dilated, (3,3), iterations=2)
cv.imshow('eroded img', eroded)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/erode.jpg',eroded)
#re-size crop image

resized = cv.resize(img2, (450,450), interpolation=cv.INTER_AREA)
cv.imshow('resized image', resized)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/resized_image.jpg',resized)
#cropping
cropped = img3[50:200, 200:400]
cv.imshow('Cropped image', cropped)
cv.imwrite('/home/rushiksaiii/projects/robot-vision-detector/processed_images/cropped.jpg',cropped)


cv.waitKey(0)