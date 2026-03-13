import numpy as np
import cv2

npz = np.load("weights.npz")
w1 = npz["w1"]
w2 = npz["w2"]
b1 = npz["b1"]
b2 = npz["b2"]

canvas = np.zeros((400, 400), dtype="uint8")
drawing = False

def draw(event, x, y, flags, param):
    global drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.circle(canvas, (x, y), 10, 255, -1)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

def preprocess(img):
    img = cv2.resize(img, (28, 28))
    img = img.astype(np.float32) / 255.0
    img = img.reshape(784, 1)  # model expects (784, m)
    return img

def Relu(x):
    return np.maximum(0, x)

def softmax(x):
    x = x - np.max(x, axis=0, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=0, keepdims=True)

def forward(w1, w2, b1, b2, x):
    z1 = w1 @ x + b1
    a1 = Relu(z1)
    z2 = w2 @ a1 + b2
    a2 = softmax(z2)
    return z1, a1, z2, a2

cv2.namedWindow("Draw Digit")
cv2.setMouseCallback("Draw Digit", draw)

while True:
    cv2.imshow("Draw Digit", canvas)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('p'):
        processed = preprocess(canvas)
        _, _, _, a2 = forward(w1, w2, b1, b2, processed)  # no .T
        prediction = int(np.argmax(a2, axis=0)[0])
        print("Predicted digit:", prediction)

    if key == ord('c'):
        canvas[:] = 0

    if key == ord('q'):
        break

cv2.destroyAllWindows()