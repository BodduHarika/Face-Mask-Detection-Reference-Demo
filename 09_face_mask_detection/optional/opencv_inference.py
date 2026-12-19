
"""Optional image crop inference, not face localization. Requires trained model."""
import sys, cv2, tensorflow as tf
img=cv2.imread(sys.argv[1])
if img is None: raise ValueError("Image not found")
img=cv2.cvtColor(cv2.resize(img,(96,96)),cv2.COLOR_BGR2RGB)
model=tf.keras.models.load_model("mask_model.keras")
print(model.predict(img[None,...]))
