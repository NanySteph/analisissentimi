# 🏨 Analizador de Sentimientos – Reseñas Hoteleras

**Estudiante:** Stephanie Mercedes Machado Alvarado
**Asignatura:** Computación en la Nube, Ing. Asalia Zavala
**Universidad:** UNAH, Campus Comayagua

## Descripción del servicio
Servicio web de Procesamiento de Lenguaje Natural (NLP) que analiza reseñas de hoteles y clasifica automáticamente su sentimiento como **Positivo**, **Neutral** o **Negativo**, mostrando el porcentaje de confianza del modelo.

El modelo es un pipeline de Scikit-Learn (**TF-IDF + Regresión Logística**) entrenado en Google Colab con una muestra balanceada de 18,000 reseñas (6,000 por clase). La app acepta reseñas en español: las traduce automáticamente al inglés (idioma del dataset) con `deep-translator` antes de clasificarlas. Se compara con un modelo preentrenado (**TextBlob**). El enfoque parte del trabajo *Text Mining de las reseñas hoteleras* (Máster Big Data & Data Science, UCM).

## Enlaces
| Recurso | Enlace |
|---|---|
| Dataset en Kaggle | https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe |
| Notebook en Google Colab | `PEGAR_ENLACE_COLAB` |
| Aplicación en Streamlit | `PEGAR_ENLACE_STREAMLIT` |

## Metodología
1. **Datos:** se unen `Negative_Review` y `Positive_Review`; se eliminan duplicados, nulos y los textos automáticos *No Negative / No Positive*.
2. **Limpieza:** minúsculas, eliminación de HTML, puntuación y caracteres especiales.
3. **Etiquetas** según `Reviewer_Score` (0–10): ≤ 4.5 Negativo · 6.0–7.5 Neutral · ≥ 9.0 Positivo. Las notas intermedias se descartan para que cada clase sea clara.
4. **División:** 80% entrenamiento / 20% prueba (estratificada).
5. **Modelo:** `TfidfVectorizer` (unigramas y bigramas) + `LogisticRegression` (C=3), exportado a `modelo_sentimientos.joblib`.

## Resultados
| Modelo | Accuracy |
|---|---|
| TF-IDF + LogisticRegression (propio) | `XX.X %` |
| TextBlob (preentrenado) | `XX.X %` |

### Métricas en Colab
![Métricas en Colab](capturas/metricas_colab.png)

### Clasificador funcionando en Streamlit
![App en Streamlit](capturas/app_streamlit.png)

## Estructura del repositorio
```
analizador-sentimientos/
├── app.py                      # Aplicación web en Streamlit
├── requirements.txt            # Dependencias
├── modelo_sentimientos.joblib  # Modelo exportado desde Colab
├── entrenamiento.ipynb         # Notebook ejecutado en Colab
├── capturas/                   # Evidencias
└── README.md
```

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
```
