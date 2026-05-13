# ETAPA 01:

from sklearn.datasets import make_regression
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Gerando uma massa de dados
x, y =  make_regression(n_samples=200, n_features=1, noise=30)

# Mostrando no gráfico:
plt.scatter(x, y)
plt.show()

# Criação do modelo
modelo = LinearRegression()

plt.scatter(x, y)
plt.plot(x, modelo.predict(x), color='red', linewidth=3)
plt.show()