import tensorflow as tf
import numpy as np

# Вхідні дані
X = np.array([
    [0, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 0, 1, 1],
    [0, 1, 0, 0],
    [0, 1, 0, 1],
    [0, 1, 1, 0],
    [0, 1, 1, 1],
    [1, 0, 0, 0],
    [1, 0, 0, 1],
    [1, 0, 1, 0],
    [1, 0, 1, 1],
    [1, 1, 0, 0],
    [1, 1, 0, 1],
    [1, 1, 1, 0],
    [1, 1, 1, 1]
], dtype=np.float32)

# Вихідні
y = np.array([0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0], dtype=np.float32)

# Створення моделі з прихованим шаром
model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# Компіляція моделі
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.05),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Навчання
model.fit(X, y, epochs=100, verbose=1)

# Перевірка
predictions = model.predict(X)

# Результат
print("Результати:")
for i in range(len(X)):
    prob = predictions[i][0]
    print(f"Вхід: {X[i]} -> Передбачення: {prob:.4f} ({round(float(prob))})")