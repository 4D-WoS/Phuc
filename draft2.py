import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf

# --- Tham số mô hình ---
np.random.seed(1)
n = 100
c = 11         # alpha = ngày sinh
phi = 0.8
sigma = 4      # beta = tháng sinh

# --- Sinh chuỗi AR(1) ---
Z_t = np.random.normal(loc=0, scale=sigma, size=n)  # N(0, σ^2)
Y_t = np.zeros(n)
for t in range(1, n):
    Y_t[t] = c + phi * Y_t[t-1] + Z_t[t]

# --- Vẽ chuỗi ---
plt.figure(figsize=(8, 4))
plt.plot(Y_t, marker='o', label=r'$AR(1): c=11, \phi=0.8, \sigma=4$')
plt.title("Chuỗi AR(1) với tham số α=11, β=4")
plt.xlabel("Thời gian (t)")
plt.ylabel(r"$Y_t$")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

# --- Vẽ hàm tự tương quan ---
plot_acf(Y_t, lags=20)
plt.title("Hàm tự tương quan (ACF) của chuỗi AR(1)")
plt.show()
