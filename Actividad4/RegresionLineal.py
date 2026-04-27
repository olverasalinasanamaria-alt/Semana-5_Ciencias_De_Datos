# ================================
# REGRESIÓN LINEAL MÚLTIPLE
# ================================

# Verificar versiones
import sys
print(sys.version)

# ================================
# Librerías
# ================================
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# ================================
# 1. Carga de datos
# ================================
df = pd.read_csv('Datos/vehicle_sales_data.csv')

print(df.head())
print(df.info())
print(df.describe())

# ================================
# 2. Limpieza de datos
# ================================
# Usamos columnas reales del dataset
df = df[['sellingprice', 'odometer', 'mmr']].dropna()

# ================================
# 3. Análisis exploratorio
# ================================
sns.pairplot(df[['sellingprice', 'odometer', 'mmr']])
plt.savefig('Visualizaciones/pairplot.png')
plt.show()

# ================================
# 4. Variables
# ================================
# Variables independientes
X = df[['odometer', 'mmr']]

# Variable dependiente
y = df['sellingprice']

# ================================
# 5. División de datos
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 6. Modelo
# ================================
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# ================================
# 7. Evaluación
# ================================
y_pred = modelo.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("R²:", r2)
print("MSE:", mse)

# ================================
# 8. Predicciones
# ================================
resultados = pd.DataFrame({
    'Valor real': y_test,
    'Valor predicho': y_pred
})

print(resultados.head())