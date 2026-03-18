import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential, Model
from keras.layers import Input, Dense, SimpleRNN, Add
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


# 1. Генеруємо дані: z = sin(x) + log(y)
def generate_data(n_samples=2000):
    x = np.random.uniform(0.1, 10, n_samples)
    y = np.random.uniform(0.1, 10, n_samples)

    z = np.sin(x) + np.log(y)

    X = np.column_stack((x, y))
    Z = z.reshape(-1, 1)

    return X, Z


# Генерація
X, Z = generate_data()

# 2. Розбиття
X_train, X_test, Z_train, Z_test = train_test_split(
    X, Z, test_size=0.2
)

# 3. Масштабування
scaler_x = MinMaxScaler()
scaler_z = MinMaxScaler()

X_train = scaler_x.fit_transform(X_train)
X_test = scaler_x.transform(X_test)

Z_train = scaler_z.fit_transform(Z_train).flatten()
Z_test = scaler_z.transform(Z_test).flatten()

# 4. Функція навчання
def train_and_evaluate(model, name, is_rnn=False):
    print(f"\nНавчання: {name}")

    if is_rnn:
        X_t = X_train.reshape((X_train.shape[0], 1, 2))
        X_v = X_test.reshape((X_test.shape[0], 1, 2))
    else:
        X_t, X_v = X_train, X_test

    model.compile(optimizer='adam', loss='mse')
    model.fit(X_t, Z_train, epochs=100, batch_size=32, verbose=0)

    Z_pred = model.predict(X_v).flatten()

    # Денормалізація
    Z_pred_real = scaler_z.inverse_transform(Z_pred.reshape(-1,1)).flatten()
    Z_test_real = scaler_z.inverse_transform(Z_test.reshape(-1,1)).flatten()

    # MAPE
    mape = np.mean(
        np.abs((Z_test_real - Z_pred_real) / (np.abs(Z_test_real) + 1e-6))
    ) * 100

    return mape


# 5. Моделі

# Feed Forward
def create_ff(neurons):
    return Sequential([
        Input(shape=(2,)),
        Dense(neurons, activation='tanh'),
        Dense(1)
    ])

# Cascade Forward
def create_cascade(layers_configs):
    inputs = Input(shape=(2,))
    x = inputs
    for neurons in layers_configs:
        x = Dense(neurons, activation='tanh')(x)

    direct_path = Dense(1)(inputs)
    hidden_path = Dense(1)(x)

    outputs = Add()([direct_path, hidden_path])
    return Model(inputs=inputs, outputs=outputs)

# Elman
def create_elman(layers_configs):
    model = Sequential()
    model.add(Input(shape=(1, 2)))
    for i, neurons in enumerate(layers_configs):
        ret_seq = i < len(layers_configs) - 1
        model.add(SimpleRNN(neurons, activation='tanh', return_sequences=ret_seq))
    model.add(Dense(1))
    return model


# 6. Запуск
configs = {
    "FF 1 шар (10 нейр.)": (create_ff(10), False),
    "FF 1 шар (20 нейр.)": (create_ff(20), False),
    "Cascade 1 шар (20 нейр.)": (create_cascade([20]), False),
    "Cascade 2 шари (10+10)": (create_cascade([10, 10]), False),
    "Elman 1 шар (15 нейр.)": (create_elman([15]), True),
    "Elman 3 шари (5+5+5)": (create_elman([5, 5, 5]), True),
}

results = {}

for name, (model, is_rnn) in configs.items():
    error = train_and_evaluate(model, name, is_rnn)
    results[name] = error


# 7. Вивід
print("\n" + "=" * 50)
print(f"{'Тип мережі':<30} | {'MAPE (%)':<15}")
print("-" * 50)
for name, error in results.items():
    print(f"{name:<30} | {error:.2f}%")
print("=" * 50)


plt.barh(list(results.keys()), list(results.values()))
plt.xlabel('MAPE (%)')
plt.title('Порівняння моделей')
plt.show()