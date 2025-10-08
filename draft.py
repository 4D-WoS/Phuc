import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from scipy import stats

np.random.seed(0)
n = 100
mu = 11          # alpha
sigma = 4        # beta
theta = 0.6

# Sinh MA(1)
Z = stats.norm.rvs(0, sigma, n+1)       # Z_t ~ N(0, beta^2)
Y = mu + Z[1:] + theta * Z[:-1]

# Vẽ chuỗi
plt.figure(figsize=(8,4))
plt.plot(Y, marker='o', lw=1)
plt.title(f"MA(1) với μ={mu}, σ={sigma}, θ={theta}")
plt.xlabel("t"); plt.ylabel("Y_t"); plt.grid(True, alpha=0.3)
plt.show()

# Vẽ ACF mẫu
plot_acf(Y, lags=20)
plt.title("ACF mẫu của MA(1)")
plt.show()

# In ACF lý thuyết (MA(1))
gamma0 = (1+theta**2)*sigma**2
gamma1 = theta*sigma**2
rho1 = gamma1/gamma0
print("ACF lý thuyết: ρ(0)=1, ρ(1)=", rho1, ", ρ(h)=0 với h≥2")