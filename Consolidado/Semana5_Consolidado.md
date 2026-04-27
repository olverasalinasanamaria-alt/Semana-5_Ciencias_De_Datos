**Curso:** QR.LSTI2309TEO — Universidad Tecmilenio  
**Alumno:** Ana Maria Olvera Salinas

---

# Parte 1: Predicción de ventas usando regresión lineal múltiple

## 1. Preparación de los datos

Para iniciar esta actividad, descargué el dataset de ventas de vehículos desde la plataforma Kaggle. Posteriormente, utilicé el lenguaje de programación Python junto con la librería pandas para cargar y manipular los datos.

La carga del dataset se realizó mediante la función read_csv(), la cual permite leer archivos en formato CSV y almacenarlos en una estructura de tipo DataFrame. Esta estructura es fundamental en el análisis de datos, ya que facilita la manipulación, limpieza y exploración de la información de manera organizada y eficiente.

Además, realicé una revisión inicial del dataset para comprender su estructura general. En esta etapa revisé:
- El número de filas y columnas
- Los tipos de datos de cada variable
- La presencia de valores nulos
- Estadísticas básicas como media, desviación estándar, valores mínimos y máximos

Este paso es muy importante porque me permitió asegurar que los datos fueran adecuados para aplicar un modelo de regresión.

### Código 

    # Importo las librerías necesarias para el análisis

    import pandas as pd  # Librería principal para manipulación de datos
    import seaborn as sns  # Librería para visualización de datos
    import matplotlib.pyplot as plt  # Librería para generar gráficas

    # Importo herramientas de machine learning
    from sklearn.model_selection import train_test_split  # Para dividir datos
    from sklearn.linear_model import LinearRegression  # Modelo de regresión lineal
    from sklearn.metrics import r2_score, mean_squared_error  # Métricas de evaluación

    # Cargo el dataset desde el archivo CSV
    df = pd.read_csv('vehicle_sales_data.csv')

    # Visualizo las primeras filas del dataset
    print(df.head())

    # Obtengo información general del dataset
    print(df.info())

    # Obtengo estadísticas descriptivas
    print(df.describe())

En esta etapa confirmé que las variables necesarias para el análisis estaban presentes y en el formato adecuado, lo cual me permitió continuar con confianza al siguiente paso.

---

## 2. Análisis exploratorio de datos

Una vez cargados los datos, procedí a realizar un análisis exploratorio. Este paso es fundamental, ya que permite identificar patrones, relaciones y posibles anomalías en los datos antes de construir el modelo.

Para este análisis utilicé la función pairplot de la librería Seaborn, la cual genera múltiples gráficos de dispersión entre las variables seleccionadas. Esto me permitió visualizar de forma clara cómo se relacionan entre sí.

### Código

    sns.pairplot(df[['sellingprice', 'odometer', 'mmr']])
    plt.show()

A partir de esta visualización, pude observar lo siguiente:

- Existe una relación inversa entre el kilometraje (odometer) y el precio de venta (sellingprice), lo cual indica que a mayor uso del vehículo, menor es su valor.
- Existe una relación positiva entre el valor estimado de mercado (mmr) y el precio de venta, lo cual tiene sentido ya que ambos están relacionados con el valor comercial del vehículo.
- Las relaciones observadas son en su mayoría lineales, lo cual justifica el uso de un modelo de regresión lineal múltiple.

Este análisis fue clave para validar que el modelo elegido es adecuado para el tipo de datos.

---

## 3. Identificación de variables

En este paso definí claramente las variables que utilizaría en el modelo.

Variables independientes:
- Kilometraje (odometer)
- Valor de mercado (mmr)

Variable dependiente:
- Precio de venta (sellingprice)

Estas variables fueron seleccionadas porque tienen una relación lógica y directa con el valor de un vehículo.

### Código

    X = df[['odometer', 'mmr']]
    y = df['sellingprice']

---

## 4. División de los datos

Para evaluar correctamente el modelo, dividí los datos en dos conjuntos:

- Conjunto de entrenamiento (80%)
- Conjunto de prueba (20%)

Esto es importante porque permite entrenar el modelo con una parte de los datos y posteriormente evaluarlo con datos que no ha visto antes, lo cual ayuda a medir su capacidad de generalización.

### Código

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

---

## 5. Modelado

En esta etapa construí el modelo de regresión lineal múltiple utilizando la clase LinearRegression de sklearn.

Este modelo busca encontrar una relación matemática entre las variables independientes y la variable dependiente.

### Código

    modelo = LinearRegression()
    modelo.fit(X_train, y_train)

---

## 6. Evaluación del modelo

Para evaluar el rendimiento del modelo utilicé dos métricas principales:

- R² (coeficiente de determinación)
- MSE (error cuadrático medio)

### Código

    y_pred = modelo.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    print("R²:", r2)
    print("MSE:", mse)

El valor de R² indica qué tanto el modelo logra explicar la variabilidad de los datos. Un valor cercano a 1 indica un buen ajuste.

El MSE mide el promedio del error al cuadrado entre los valores reales y los predichos. Un valor más bajo indica mejor precisión.

---

## 7. Predicción

Para analizar el desempeño del modelo, comparé los valores reales con los valores predichos.

    resultados = pd.DataFrame({
        'Valor real': y_test,
        'Valor predicho': y_pred
    })

    print(resultados.head())

Esto me permitió observar directamente qué tan cercanas son las predicciones del modelo respecto a la realidad.

---

## 8. Conclusión de la Parte 1

Con los resultados que obtuve, puedo decir que el modelo de regresión lineal múltiple funciona muy bien.

El valor de R² fue de aproximadamente 0.9686, lo que significa que el modelo logra explicar casi todo el comportamiento del precio de venta de los vehículos (alrededor del 96.86%). En otras palabras, las variables que usé (kilometraje y valor de mercado) sí tienen mucha relación con el precio, y el modelo las está aprovechando correctamente.

En cuanto al error (MSE), el valor fue de 2,995,581. Aunque se ve grande, esto es normal porque estamos trabajando con precios altos, entonces es lógico que el error también sea alto en números.

Cuando comparé los valores reales con los predichos, noté que el modelo se acerca bastante. Por ejemplo:

Un carro que costaba 11200 fue estimado en 12343
Otro de 17400 fue estimado en 17151

Esto demuestra que el modelo predice bastante bien en la mayoría de los casos.

Aun así, el modelo no es perfecto, ya que hay pequeñas diferencias entre lo real y lo que predice. Esto puede pasar porque no incluí otras cosas importantes como la marca, el año o el estado del vehículo, que también influyen en el precio.

En general, considero que el modelo es muy bueno para este problema, ya que logra predecir los precios con bastante precisión. Sin embargo, podría mejorar si se agregan más variables para hacerlo todavía más completo.

---

# Parte 2: Análisis de sobrevivencia en el Titanic con regresión logística binaria

## 1. Preparación de los datos

Para esta parte, descargué el dataset del Titanic y lo cargué en Python utilizando pandas.

### Código

    import pandas as pd

    df = pd.read_csv('titanic.csv')
    print(df.head())

---

## 2. Limpieza de datos

En esta etapa limpié el dataset eliminando columnas irrelevantes y preparando los datos para el modelo.

También convertí variables que estaban en formato texto a formato numérico para que el modelo pudiera procesarlas correctamente.

### Código

    df = df.drop(['name', 'ticket', 'cabin'], axis=1)

    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    df['fare'] = pd.to_numeric(df['fare'], errors='coerce')

    df = df.dropna()

Esto aseguró que el dataset fuera consistente y sin valores problemáticos.

---

## 3. Conversión de variables

Convertí variables categóricas a formato numérico para poder utilizarlas en el modelo.

### Código

    df['sex'] = df['sex'].map({'male': 0, 'female': 1})
    df['pclass'] = df['pclass'].astype('category')

---

## 4. Visualización

Realicé una gráfica para analizar la relación entre el sexo y la sobrevivencia.

### Código

    import seaborn as sns
    import matplotlib.pyplot as plt

    sns.barplot(x='sex', y='survived', data=df)
    plt.show()

Observé que existe una diferencia clara en la tasa de sobrevivencia entre hombres y mujeres.

---

## 5. Prueba t-test

Aplicando la prueba t-test pude evaluar si la edad influye en la sobrevivencia.

### Código

    from scipy.stats import ttest_ind

    grupo1 = df[df['survived'] == 1]['age']
    grupo2 = df[df['survived'] == 0]['age']

    t_stat, p_value = ttest_ind(grupo1, grupo2)

    print("t-stat:", t_stat)
    print("p-value:", p_value)

Si el valor p es menor a 0.05, se concluye que existe una diferencia significativa.

---

## 6. División de datos

    from sklearn.model_selection import train_test_split

    X = df[['pclass', 'sex', 'age', 'fare']]
    y = df['survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

---

## 7. Creación del modelo

    from sklearn.linear_model import LogisticRegression

    modelo = LogisticRegression()
    modelo.fit(X_train, y_train)

---

## 8. Coeficientes y odds ratio

    import numpy as np

    coeficientes = modelo.coef_[0]
    odds_ratio = np.exp(coeficientes)

    print("Coeficientes:", coeficientes)
    print("Odds Ratio:", odds_ratio)

Estos valores me permitieron interpretar qué variables tienen mayor impacto en la probabilidad de sobrevivencia.

---

## 9. Evaluación del modelo

    from sklearn.metrics import accuracy_score

    y_pred = modelo.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", accuracy)

---

## 10. Conclusión de la Parte 2

En esta parte utilicé la regresión logística para analizar qué factores influyen en la sobrevivencia de los pasajeros del Titanic. Con el modelo pude ver que sí es posible predecir, en muchos casos, si una persona sobrevivió o no.

El modelo tuvo una precisión de aproximadamente 73%, lo cual significa que acertó en la mayoría de los casos, aunque no es perfecto. Aun así, es un resultado bastante bueno considerando que solo se usaron algunas variables.

Lo que más me llamó la atención fue que el sexo fue la variable más importante, ya que las mujeres tenían mucha mayor probabilidad de sobrevivir. También la clase del pasajero influyó bastante, porque las personas de clases más altas tenían más posibilidades de sobrevivir. La edad y el precio del boleto también influyen, pero no tanto como las otras variables.

En general, el modelo funciona bien y ayuda a entender qué factores fueron más importantes en ese evento. Sin embargo, creo que podría mejorar si se agregan más datos o se ajusta mejor el modelo. Aun así, esta actividad me ayudó a entender cómo se puede usar la regresión logística para resolver problemas reales de clasificación.

---

## 11. Evidencias visuales del correcto funcionamiento 

En esta sección se presentan las evidencias visuales obtenidas durante la ejecución de los programas desarrollados. Estas evidencias permiten comprobar que tanto el modelo de regresión lineal como el de regresión logística funcionan correctamente.

---

### 11.1 Resultados en terminal

Las siguientes imágenes muestran la salida generada en la terminal al ejecutar los scripts de Python. En ellas se pueden observar métricas, resultados numéricos y confirmación de que los modelos fueron entrenados y evaluados correctamente.

![Resultado ejecución 1](../Visualizaciones/image1.png)

![Resultado ejecución 2](../Visualizaciones/image2.png)

![Resultado ejecución 3](../Visualizaciones/image3.png)

![Resultado ejecución 4](../Visualizaciones/image4.png)

Estas salidas incluyen información relevante como:
- Valores de predicción
- Métricas de evaluación (por ejemplo, precisión o R²)
- Resultados del procesamiento de datos

Lo anterior confirma que ambos programas se ejecutaron sin errores y generaron resultados coherentes.

---

### 11.2 Análisis gráfico de los datos

A continuación se presentan las visualizaciones generadas para analizar el comportamiento de los datos:

![Pairplot](../Visualizaciones/pairplot.png)

Este gráfico permite observar la relación entre múltiples variables, ayudando a identificar patrones y correlaciones importantes.

---

### 11.3 Análisis del dataset Titanic

Se incluye la siguiente visualización relacionada con la supervivencia de los pasajeros:

![Supervivencia por sexo](../Visualizaciones/sobrevivencia_sexo.png)

Esta gráfica muestra la relación entre el sexo de los pasajeros y su probabilidad de supervivencia, lo cual fue un factor relevante en el modelo de regresión logística.

---

### 11.4 Conclusión de evidencias

Las evidencias presentadas permiten confirmar que:
- Los programas fueron ejecutados correctamente desde la terminal.
- Se obtuvieron resultados numéricos válidos.
- Las visualizaciones apoyan el análisis realizado.
- Los modelos implementados funcionan de manera adecuada.

En conjunto, estas pruebas respaldan la calidad y validez de toda la actividad desarrollada.

## Conclusión general

Esta actividad me permitió aplicar modelos de regresión en problemas reales.

Comprendí la importancia de:
- Preparar correctamente los datos
- Analizar la información antes de modelar
- Evaluar el desempeño del modelo
- Interpretar los resultados

Finalmente, aprendí que la ciencia de datos no solo consiste en construir modelos, sino en entender y explicar los resultados obtenidos.