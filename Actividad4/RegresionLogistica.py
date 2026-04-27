# ================================
# REGRESIÓN LOGÍSTICA BINARIA
# ================================

import sys
print(sys.version)

# ================================
# Librerías
# ================================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from scipy.stats import ttest_ind

# ================================
# 1. Carga de datos
# ================================
df = pd.read_csv('Datos/titanic.csv')

print(df.head())
print(df.info())

# ================================
# 2. Limpieza de datos
# ================================
df = df.drop(['name', 'ticket', 'cabin'], axis=1, errors='ignore')

# Convertir columnas que están como texto a número
df['age'] = pd.to_numeric(df['age'], errors='coerce')
df['fare'] = pd.to_numeric(df['fare'], errors='coerce')

# Eliminar nulos
df = df.dropna()

# ================================
# 3. Conversión de variables
# ================================
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

df['pclass'] = df['pclass'].astype('category')

# ================================
# 4. Visualización
# ================================
os.makedirs('Visualizaciones', exist_ok=True)

sns.barplot(x='sex', y='survived', data=df)
plt.title("Sobrevivencia por sexo")
plt.savefig('Visualizaciones/sobrevivencia_sexo.png')
plt.show()

# ================================
# 5. Prueba t-test
# ================================
grupo1 = df[df['survived'] == 1]['age']
grupo2 = df[df['survived'] == 0]['age']

t_stat, p_value = ttest_ind(grupo1, grupo2)

print("t-stat:", t_stat)
print("p-value:", p_value)

# ================================
# 6. Variables y división de datos
# ================================
X = df[['pclass', 'sex', 'age', 'fare']]
y = df['survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 7. Modelo
# ================================
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_train, y_train)

# ================================
# 8. Coeficientes y odds ratio
# ================================
coeficientes = modelo.coef_[0]
odds_ratio = np.exp(coeficientes)

print("Coeficientes:", coeficientes)
print("Odds Ratio:", odds_ratio)

# ================================
# 9. Evaluación
# ================================
y_pred = modelo.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# ================================
# 10. Predicciones
# ================================
resultados = pd.DataFrame({
    'Valor real': y_test,
    'Predicción': y_pred
})

print(resultados.head())