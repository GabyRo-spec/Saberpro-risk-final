# Predicción del riesgo de bajo desempeño en Saber Pro

**Proyecto integrador – Universidad Santo Tomás, Seccional Tunja**  
**Asignaturas:** Minería de Datos, Machine Learning y Cloud Computing  
**Autores:** Mario Aparicio · William Gutiérrez · Gabriela Rojas

---

## 1. ¿De qué trata el proyecto?

En este proyecto desarrollamos una herramienta que busca identificar, antes de la presentación de las pruebas Saber Pro, estudiantes que podrían tener un mayor riesgo de obtener resultados bajos.

La idea es usar información que ya se conoce del estudiante —por ejemplo, su modalidad de estudio, estrato, edad, condiciones familiares y horas de trabajo— para estimar una probabilidad de riesgo. El resultado puede servir como una señal de alerta para que las instituciones revisen qué estudiantes podrían necesitar acompañamiento académico.

La herramienta **no busca etiquetar ni excluir estudiantes**. Es un apoyo para orientar acciones de acompañamiento y debe interpretarse junto con el contexto de cada persona.

## 2. Objetivo

Construir y poner en funcionamiento un proceso que permita:

- Organizar y preparar los datos relacionados con Saber Pro.
- Explorar qué características presentan relación con los resultados.
- Comparar diferentes modelos de Machine Learning.
- Crear una API que reciba información de un estudiante y devuelva una estimación de riesgo.
- Desplegar esa API en AWS y dejar evidencia de su funcionamiento.

## 3. Datos utilizados y preparación

Se trabajó con registros anonimizados de Saber Pro correspondientes al periodo 2018–2022. El archivo original contenía **4.645 registros y 57 columnas**.

Durante la preparación se revisaron duplicados, identificadores repetidos, registros sin verificación de identidad y resultados inválidos o incompletos. Después de este proceso, el conjunto quedó con **4.379 registros y 47 columnas**.

Para construir la variable de riesgo se calculó el promedio de cinco módulos:

- Razonamiento cuantitativo.
- Comunicación escrita.
- Lectura crítica.
- Inglés.
- Competencias ciudadanas.

Se consideró como grupo de riesgo al 25 % de estudiantes con los promedios más bajos. El punto de corte obtenido fue aproximadamente **136,3 puntos**. Esta definición se utiliza para el análisis del proyecto y no representa una clasificación oficial del ICFES.

Los archivos de datos se encuentran en `data/raw/` y `data/processed/`. Los registros están anonimizados; aun así, antes de compartirlos se debe verificar que su publicación esté permitida por las condiciones de uso de la fuente.

## 4. Exploración y minería de datos

En el análisis se encontraron diferencias entre algunos grupos. Por ejemplo:

- El porcentaje de riesgo observado fue de aproximadamente **15,6 %** en la modalidad presencial y **50,9 %** en distancia.
- En el estrato 1, el riesgo observado fue de **32,3 %**, mientras que en el estrato 4 fue de **12,5 %**.
- El promedio fue de **159,1 puntos** entre quienes no trabajaban y de **146,5 puntos** entre quienes trabajaban más de 30 horas.

También se aplicó agrupamiento con K-Means usando variables disponibles antes del examen. Se trabajó con cuatro grupos para describir perfiles de estudiantes. El resultado de silueta fue cercano a **0,12**, por lo que los grupos presentan bastante similitud entre sí y deben tomarse como una exploración, no como categorías definitivas.

Además, se incorporó información de acreditación de instituciones proveniente del SNIES para hacer comparaciones descriptivas. Estas relaciones muestran patrones en los datos, pero **no demuestran que una característica sea la causa de un resultado**.

## 5. Modelos de Machine Learning

Se compararon varios modelos de clasificación, entre ellos regresión logística, K vecinos cercanos, máquinas de soporte vectorial, árbol de decisión, Random Forest, Extra Trees, AdaBoost y Gradient Boosting.

El modelo Gradient Boosting obtuvo el mejor resultado promedio en validación cruzada según PR-AUC (**0,785**). Sin embargo, para la API se eligió **regresión logística**, porque permite explicar de una manera más sencilla cómo se obtiene la estimación y facilita su ejecución en un entorno ligero.

En la prueba con datos separados para evaluación, la regresión logística obtuvo:

| Métrica | Resultado |
|---|---:|
| AUC ROC | 0,769 |
| PR-AUC | 0,493 |
| Brier score | 0,158 |
| Precisión con el umbral de referencia | 0,513 |
| Recall con el umbral de referencia | 0,438 |

Para la demostración se utilizó un umbral de aproximadamente **0,4036**. Con ese punto de corte, el sistema marcó cerca del **21,35 %** de los registros de prueba como posibles casos de riesgo. Estas métricas describen el desempeño en el conjunto de evaluación y no garantizan el mismo resultado en otros grupos o poblaciones.

### Consideraciones de uso responsable

El análisis mostró diferencias importantes entre modalidades. Por ejemplo, el modelo tuvo un AUC aproximado de **0,557** en distancia y de **0,726** en presencial. Por esta razón, una predicción no debe usarse por sí sola para tomar decisiones sobre una persona.

La herramienta debe servir para revisar posibles necesidades de apoyo, no para negar oportunidades, limitar el acceso a programas o establecer conclusiones definitivas sobre el desempeño futuro de un estudiante. También es importante revisar periódicamente el comportamiento del modelo en distintos grupos.

## 6. Aplicación de demostración y API

El proyecto incluye una aplicación sencilla para ingresar datos de un estudiante y consultar la estimación del modelo.

Para ejecutar la demostración local desde la carpeta principal del proyecto:

```bash
pip install -r requirements.txt
python demo_local.py
```

Después, abre en el navegador:

```text
http://localhost:8001
```

La API cuenta con estas rutas:

| Método | Ruta | Función |
|---|---|---|
| GET | `/health` | Comprueba que el servicio esté disponible. |
| POST | `/predict` | Recibe datos en formato JSON y devuelve la estimación de riesgo. |
| GET | `/` | Muestra la página de demostración. |

Ejemplo de solicitud para `POST /predict`:

```json
{
  "estrato": 2,
  "fami_educacionmadre": 4,
  "horas_trabajo": 3,
  "valor_matricula": 2,
  "edad": 24,
  "estu_metodo_prgm": "PRESENCIAL",
  "inst_origen": "OFICIAL NACIONAL",
  "estu_genero": "F"
}
```

La respuesta incluye la probabilidad estimada y un indicador que señala si se supera el umbral configurado. El servicio valida que la entrada sea un objeto JSON y que incluya al menos una variable reconocida, además de revisar valores numéricos inválidos.

## 7. Despliegue en AWS

La API se desplegó en AWS utilizando una arquitectura sencilla:

- **AWS Lambda:** ejecuta la lógica de la API.
- **Lambda Function URL:** permite consultar el servicio mediante una dirección HTTPS.
- **Amazon S3:** almacena el archivo del modelo utilizado por la función.
- **CloudWatch Logs:** permite consultar los registros de ejecución.
- **AWS Budgets:** ayuda a vigilar el gasto de la cuenta.
- **Terraform:** permite definir y administrar la infraestructura mediante archivos de configuración.

La función Lambda se configuró con Python 3.12. El modelo se exportó a un archivo JSON para que la API pudiera utilizarlo sin tener que cargar todas las librerías de entrenamiento.

La infraestructura se planteó buscando mantener los recursos dentro de los límites gratuitos disponibles, pero **AWS puede generar cobros** según el uso, la región y las condiciones vigentes de la cuenta. Por eso es importante revisar los presupuestos y los consumos. La evidencia del despliegue y de las pruebas se encuentra en `evidencia/`.

La dirección real de la API se puede consultar en la salida de Terraform guardada en `evidencia/05_outputs.txt` o en los outputs del despliegue.

## 8. Estructura del repositorio

```text
saberpro-risk-final/
├── api/                 # Código de la API y modelo exportado
├── data/
│   ├── raw/              # Datos originales
│   └── processed/        # Datos preparados y predicciones
├── evidencia/           # Capturas y resultados de pruebas en AWS
├── models/              # Modelo entrenado
├── reports/             # Resultados, estadísticas y figuras
├── src/                 # Scripts de limpieza, análisis y entrenamiento
├── terraform/           # Archivos para crear la infraestructura en AWS
├── demo_local.py        # Aplicación de demostración local
├── requirements.txt     # Dependencias de Python
└── run_all.sh           # Ejecución del flujo de análisis
```

## 9. Archivos principales

- `src/01_clean.py`: limpieza y preparación de los datos.
- `src/02_eda.py`: análisis exploratorio.
- `src/03_mining.py` y `src/03b_mining_extra.py`: minería y agrupamiento.
- `src/04_ml.py`: entrenamiento y comparación de modelos.
- `src/06_cost_estimate.py`: estimación de costos.
- `src/07_diagrams_es.py` y `src/10_build_report_es.py`: generación de recursos e informe en español.
- `api/app.py`: lógica de la API y página de demostración.
- `demo_local.py`: ejecución local de la aplicación.
- `terraform/`: definición de los recursos de AWS.
- `evidencia/`: archivos que permiten revisar las pruebas del despliegue.

## 10. Reproducir el análisis

Desde la carpeta principal, instala las dependencias:

```bash
pip install -r requirements.txt
```

El archivo `run_all.sh` reúne los pasos para regenerar los resultados del proyecto. En Windows se puede ejecutar desde una terminal que tenga Bash disponible:

```bash
bash run_all.sh
```

Algunos pasos pueden tardar dependiendo del equipo y de las dependencias instaladas. La ejecución del análisis no es necesaria para consultar la demostración local si ya se encuentran disponibles los archivos del modelo.

## 11. Evidencias

En la carpeta `evidencia/` se guardaron archivos de texto, respuestas de la API y capturas relacionadas con la creación de infraestructura y las pruebas del servicio. Allí se pueden consultar, entre otros, los resultados de Terraform, la prueba de salud (`/health`), una solicitud de predicción (`/predict`) y capturas de la función Lambda y de la demostración en el navegador.

## 12. Conclusión

Con este proyecto se integraron varias etapas: preparación de datos, análisis, comparación de modelos, construcción de una API y despliegue en la nube. El trabajo permitió pasar de un conjunto de datos a una herramienta funcional que entrega una estimación de riesgo a partir de información previa a la prueba.

Los resultados también muestran que el modelo tiene limitaciones y que su comportamiento no es igual en todos los grupos. Por eso, su uso debe ser cuidadoso y estar acompañado de revisión humana. Su propósito es aportar información para orientar apoyos académicos, no reemplazar las decisiones de las instituciones ni definir el futuro de los estudiantes.
