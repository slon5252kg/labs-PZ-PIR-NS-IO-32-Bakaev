import cv2
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Flatten
from keras.datasets import mnist
from keras.utils import to_categorical
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Завантажуємо набір даних MNIST з рукописними цифрами
print("Завантаження даних MNIST...")

# Дані діляться на тренувальні та тестові
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Нормалізуємо значення пікселів
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Перетворюємо мітки цифр у формат one-hot
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Створюємо нейронну мережу прямого поширення
model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(256, activation="relu"),
    Dense(128, activation="relu"),
    Dense(10, activation="softmax")
])

# Налаштовуємо параметри навчання
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Починаємо навчання моделі на тренувальних даних
print("Навчання моделі...")
history = model.fit(
    x_train,
    y_train_cat,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

# Перевіряємо точність моделі на тестових даних
print("Тестування...")
loss, acc = model.evaluate(x_test, y_test_cat)
print(f"Accuracy на тесті: {acc*100:.2f}%")

# Будуємо графік точності під час навчання
plt.plot(history.history['accuracy'], label='Точність на train')
plt.plot(history.history['val_accuracy'], label='Точність на валідації')
plt.title('Навчання нейронної мережі')
plt.xlabel('Епоха')
plt.ylabel('Точність')
plt.legend()
plt.grid(True)
plt.show()

# Отримуємо передбачення моделі для тестових даних
y_pred_probs = model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Створюємо матрицю помилок
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Матриця помилок")
plt.xlabel("Передбачено")
plt.ylabel("Справжнє значення")
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Створюємо біле полотно на якому можна малювати цифру
canvas = np.ones((280, 280), dtype=np.uint8) * 255
drawing = False
last_x, last_y = None, None

# Функція яка дозволяє малювати цифру мишкою
def draw(event, x, y, flags, param):
    global drawing, last_x, last_y
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        last_x, last_y = x, y
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cv2.line(canvas, (last_x, last_y), (x, y), 0, 20)
        last_x, last_y = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False


window_name = "Enter=розпізнати, C=очистити, Q=вийти"
cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, draw)

# Основний цикл програми
while True:
    cv2.imshow(window_name, canvas)
    key = cv2.waitKey(20) & 0xFF

    # Enter — модель розпізнає намальовану цифру
    if key == 13:
        img = 255 - canvas
        img = cv2.resize(img, (28, 28))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)
        pred_class = np.argmax(prediction)
        confidence = np.max(prediction) * 100

        print(f"Передбачено: {pred_class} ({confidence:.2f}%)")

    # Очистити полотно
    elif key == ord('c'):
        canvas[:] = 255

    # Завершити програму
    elif key == ord('q'):
        break

cv2.destroyAllWindows()