# Predicción del riesgo de bajo desempeño en Saber Pro

**Proyecto académico – Universidad Santo Tomás, Seccional Tunja**  
**Integrantes:** Mario Aparicio, William Gutiérrez y Gabriela Rojas

---

## 1. ¿De qué se trata nuestro proyecto?

En este proyecto quisimos crear una herramienta que ayude a identificar estudiantes que podrían tener dificultades en los resultados de las pruebas Saber Pro.

La idea fue trabajar con información que se puede conocer antes de presentar el examen, como la edad, el estrato, la modalidad de estudio, las horas de trabajo y algunos datos del entorno familiar. Con esa información, el sistema calcula una probabilidad que puede servir como señal para revisar si un estudiante podría necesitar acompañamiento.

No buscamos ponerles etiquetas a los estudiantes ni decir quién va a obtener un resultado bajo. Lo que queremos es ofrecer una ayuda para que las instituciones puedan prestar atención y brindar apoyo cuando sea necesario.

## 2. ¿Qué nos propusimos hacer?

Durante el desarrollo del proyecto nos propusimos:

- Organizar y revisar los datos que íbamos a utilizar.
- Analizar la información para encontrar algunos patrones.
- Probar diferentes modelos para escoger uno que nos sirviera para hacer las predicciones.
- Crear una aplicación sencilla donde se puedan ingresar los datos de un estudiante.
- Publicar la aplicación en AWS para que se pueda probar desde internet.
- Dejar los archivos y las evidencias organizados en este repositorio.

## 3. Los datos que utilizamos

Trabajamos con registros anonimizados de Saber Pro de los años 2018 a 2022. Al comienzo teníamos **4.645 registros y 57 columnas**.

Antes de empezar con el análisis revisamos la información para quitar filas repetidas, registros que no cumplían las condiciones definidas y resultados incompletos o inválidos. Después de esa revisión nos quedaron **4.379 registros y 47 columnas**.

Para saber cuáles estudiantes estaban dentro del grupo de riesgo, calculamos el promedio de cinco módulos:

- Razonamiento cuantitativo.
- Comunicación escrita.
- Lectura crítica.
- Inglés.
- Competencias ciudadanas.

Luego tomamos el 25 % de los promedios más bajos como grupo de riesgo. En nuestros datos, el punto de corte quedó cerca de **136,3 puntos**. Esta fue una definición que usamos para desarrollar el proyecto; no es una clasificación oficial del ICFES.

Los datos originales y los que quedaron después de la limpieza están en las carpetas `data/raw/` y `data/processed/`.

## 4. ¿Qué encontramos al revisar los datos?

Al explorar la información encontramos diferencias entre algunos grupos. Por ejemplo:

- En nuestros datos, el riesgo observado fue de aproximadamente **15,6 %** en estudiantes de modalidad presencial y **50,9 %** en modalidad a distancia.
- Para el estrato 1, el porcentaje observado fue de **32,3 %**, mientras que para el estrato 4 fue de **12,5 %**.
- Quienes no trabajaban tuvieron un promedio de **159,1 puntos**, mientras que quienes trabajaban más de 30 horas tuvieron un promedio de **146,5 puntos**.

También usamos K-Means para organizar los registros en cuatro grupos y observar perfiles parecidos entre estudiantes. La medida de separación de esos grupos fue baja (silueta cercana a **0,12**), así que entendimos que no son grupos completamente separados. Los usamos como una forma de explorar los datos, no como categorías definitivas.

Además, revisamos información de acreditación de instituciones para hacer algunas comparaciones. Estos resultados nos muestran diferencias y patrones dentro de los datos, pero no significan que una condición sea la causa directa de un resultado.

## 5. Los modelos que probamos

Después de preparar y revisar los datos, comparamos varios modelos para ver cuál podía reconocer mejor los casos que habíamos definido como de riesgo. Probamos, entre otros, regresión logística, K vecinos cercanos, máquinas de soporte vectorial, árboles de decisión, Random Forest, Extra Trees, AdaBoost y Gradient Boosting.

El modelo Gradient Boosting tuvo el mejor resultado promedio durante la validación, con un PR-AUC de **0,785**. Sin embargo, para poner en funcionamiento la aplicación escogimos **regresión logística**, porque es más sencilla de explicar y nos permitía llevar el modelo a la API de una forma más ligera.

En las pruebas con los datos separados para evaluar el modelo, obtuvimos estos resultados:

| Resultado | Valor |
|---|---:|
| AUC ROC | 0,769 |
| PR-AUC | 0,493 |
| Brier score | 0,158 |
| Precisión con el umbral utilizado | 0,513 |
| Recall con el umbral utilizado | 0,438 |

Para marcar un posible caso de riesgo usamos un umbral cercano a **0,4036**. Con ese valor, el modelo señaló aproximadamente el **21,35 %** de los registros de prueba.

Estas cifras nos sirven para entender cómo se comportó el modelo durante nuestras pruebas. No significan que siempre vaya a acertar ni que los resultados sean iguales con otros grupos de estudiantes.

### Algo importante sobre el uso de las predicciones

Durante el análisis vimos que el comportamiento del modelo no fue igual en todas las modalidades. Por ejemplo, el AUC fue aproximadamente **0,557** en distancia y **0,726** en presencial.

Por eso creemos que el resultado debe revisarse con cuidado y junto con la situación de cada estudiante. La herramienta no debe utilizarse para negar oportunidades, excluir personas ni tomar decisiones definitivas. Su propósito es ayudar a identificar posibles necesidades de acompañamiento.

## 6. Prueba la aplicación desde internet

Esta es la forma más sencilla de conocer el resultado de nuestro trabajo: **no necesitas descargar el proyecto ni instalar programas**.

<https://thebaves72fk4245prg5w62a7m0oqlih.lambda-url.us-east-1.on.aws/>

Al abrir el enlace encontrarás el formulario de nuestra aplicación. Allí puedes ingresar los datos de prueba y solicitar una predicción.

También dejamos un enlace para revisar si el servicio está respondiendo:

<https://thebaves72fk4245prg5w62a7m0oqlih.lambda-url.us-east-1.on.aws/health>

Si todo está funcionando, debe aparecer una respuesta indicando que el estado es `ok`.

### Un ejemplo para hacer una prueba

Puedes ingresar estos mismos datos en el formulario:

| Dato | Valor |
|---|---|
| Edad | 24 |
| Estrato | 2 |
| Educación de la madre | 4 |
| Horas de trabajo | 3 |
| Valor de matrícula | 2 |
| Modalidad | PRESENCIAL |
| Origen de la institución | OFICIAL NACIONAL |
| Género | F |

Con esta combinación, en una de nuestras pruebas obtuvimos una probabilidad cercana al **32,36 %**. El resultado puede mostrarse con pequeñas diferencias de redondeo.

La aplicación también permite revisar el resultado de una manera sencilla, sin tener que escribir directamente una solicitud para la API.

## 7. ¿Cómo hicimos para que funcionara en internet?

Para que otras personas pudieran probar la aplicación, la publicamos en AWS. En palabras sencillas, usamos estos servicios:

- **Lambda:** es donde se ejecuta el código que recibe los datos y calcula la predicción.
- **S3:** allí guardamos el archivo del modelo que utiliza la aplicación.
- **CloudWatch:** nos permite revisar los registros y comprobar qué sucede cuando se ejecuta el servicio.
- **AWS Budgets:** lo configuramos para estar pendientes de posibles gastos.
- **Terraform:** nos ayudó a organizar la creación de los recursos de AWS.

La función se configuró con Python 3.12. También dejamos una dirección web para abrir el formulario y otra para revisar si el servicio está activo.

Aunque buscamos utilizar recursos que se ajustaran a las opciones gratuitas de AWS, eso no garantiza que el uso sea siempre gratis. Los cobros dependen del consumo y de las condiciones de la cuenta, por eso es importante revisar el presupuesto.

Las capturas y los archivos que guardamos durante las pruebas están en la carpeta `evidencia/`.

## 8. ¿Qué hay dentro de este repositorio?

Organizamos los archivos en varias carpetas para que sea más fácil encontrar cada parte del trabajo:

```text
saberpro-risk-final/
├── api/                 # Archivos que permiten hacer las predicciones
├── data/
│   ├── raw/              # Datos con los que comenzamos
│   └── processed/        # Datos después de la limpieza
├── evidencia/           # Capturas y pruebas del funcionamiento en AWS
├── models/              # Modelo que entrenamos
├── reports/             # Resultados, estadísticas y gráficas
├── src/                 # Programas que usamos para limpiar y analizar
├── terraform/           # Archivos para organizar los recursos de AWS
├── demo_local.py        # Aplicación para probar desde el computador
├── requirements.txt     # Herramientas de Python que necesita el proyecto
└── run_all.sh           # Archivo que reúne los pasos del análisis
```

Algunos archivos que pueden ser útiles para conocer el proceso son:

- `src/01_clean.py`: lo usamos para limpiar y preparar los datos.
- `src/02_eda.py`: contiene el análisis exploratorio.
- `src/03_mining.py` y `src/03b_mining_extra.py`: reúnen el trabajo de minería y agrupamiento.
- `src/04_ml.py`: contiene las pruebas y comparación de modelos.
- `api/app.py`: contiene el funcionamiento de la API y el formulario.
- `demo_local.py`: permite abrir la aplicación en el computador.
- `terraform/`: contiene los archivos que usamos para organizar el despliegue en AWS.

## 9. Si quieres ejecutar la aplicación en tu computador

También dejamos la opción de probar la aplicación localmente. Para hacerlo, primero debes tener Python instalado y abrir una terminal en la carpeta principal del proyecto.

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Después inicia la aplicación:

```bash
python demo_local.py
```

Cuando aparezca el mensaje de que el servidor está funcionando, abre esta dirección en el navegador:

```text
http://localhost:8001
```

## 10. ¿Qué aprendimos y qué nos queda claro?

Con este trabajo pudimos recorrer varias etapas de un proyecto de datos: empezamos organizando la información, después buscamos patrones, comparamos modelos y finalmente construimos una aplicación que se puede probar desde internet.

También aprendimos que obtener una buena métrica no es lo único importante. Hay que revisar cómo se comporta el modelo con diferentes grupos y entender que una predicción puede equivocarse. Por eso, consideramos que esta herramienta debe servir como apoyo para orientar el acompañamiento académico y siempre debe existir una revisión humana.

Gracias por visitar nuestro proyecto.
