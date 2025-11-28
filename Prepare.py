import cv2
import keras
import numpy as np

cat_detector = keras.models.load_model('finalSegCNN.h5')

cat_detector.summary()

rgb_image_to_use = cv2.imread('G:/uni/ongoing/8/ComputerVision/lab/erg2/unet/input/validation/cat.74.jpg')
original_shape = rgb_image_to_use.shape
rgb_image_to_use = cv2.resize(rgb_image_to_use, (240, 240))

tensor_input_image = np.expand_dims(rgb_image_to_use, axis=0)

models_annotation = cat_detector.predict(tensor_input_image)

annotated_image = np.squeeze(models_annotation, axis=0)

annotated_image = np.argmin(annotated_image, axis=2).astype('uint8')

annotated_image = cv2.resize(annotated_image, (original_shape[0], original_shape[1]))

annotated_image = 255 * annotated_image
filename = 'cat.74.jpg'
cv2.imwrite(filename, annotated_image)

#cv2.namedWindow("Original Image", cv2.WINDOW_NORMAL)
#cv2.imshow("Original Image", rgb_image_to_use)
#cv2.waitKey()

#cv2.namedWindow("Annotated Image", cv2.WINDOW_NORMAL)
#cv2.imshow("Annotated Image", annotated_image)
#cv2.waitKey()

#cv2.destroyAllWindows()