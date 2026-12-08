# Reconocimiento y conteo de billetes mexicanos con YOLOv8s

Trabajo Terminal TT2026-2_IA16 — Ingeniería en Inteligencia Artificial, UPIIT, Instituto Politécnico Nacional.
Autor: Luis Ervey Guzmán Hernández. Asesor: M.C. Gerardo Texis Texis.

Sistema que reconoce y cuenta billetes mexicanos vigentes ($20, $50, $100, $200, $500 y $1000) en una fotografía y anuncia el monto por voz, pensado para asistir a personas con discapacidad visual.

## Resultados principales

| Medición | Resultado |
|---|---|
| Detección en el conjunto de prueba (modelo final, semilla 42) | mAP@0.5 = 97.16%, precision = 96.55%, recall = 93.47% |
| Variación entre tres semillas | mAP@0.5 = 96.94% ± 0.12 |
| Monto exacto en escenas de varios billetes (prueba) | 72.5% (37 de 51); 69.9% ± 3.0 entre semillas |
| Billetes nunca fotografiados para el conjunto | monto exacto en 15 de 15 fotografías |
| Sesión en vivo con el prototipo | monto exacto en 35 de 36 tomas; mediana de 70 ms por toma en CPU |
| Video (12 secuencias) | el monto más frecuente coincide con el real en 9 de 12 |
| Limitación declarada | no distingue billetes auténticos de reproducciones (11 de 12 detectadas como billetes) |

## Estructura

```
entrenamiento_yolov8.ipynb   Cuaderno de Colab: partición, entrenamiento, evaluación y análisis
data.yaml                    Clases del modelo, en el orden con que se entrenó
requirements.txt             Dependencias del cuaderno
prototipo/                   prototipo_voz.py, verificar_montos.py y sus dependencias
resultados/                  Registros de la sesión en vivo y de la validación del prototipo
```

## Datos

Las imágenes no se incluyen en este repositorio. El conjunto se administra en Roboflow (proyecto `billetes-mexicanos-b3s1u`): la versión 2 (2,911 imágenes) es la del modelo final y la versión 3 (2,921 imágenes) la del reentrenamiento con escenas densas.

El cuaderno descarga el conjunto con una llave de Roboflow guardada en los secretos de Colab con el nombre `ROBOFLOW_KEY`; ninguna llave está escrita en el código.

La partición en entrenamiento, validación y prueba no viene de Roboflow: la hace el cuaderno, agrupando las tomas casi idénticas por *hash* perceptual (umbral de 8 bits) para que ningún grupo quede repartido entre particiones.

## Modelo

Los pesos del modelo final (`best_v2_final.pt`: configuración de red completa, versión 2 del conjunto, semilla 42) están en el *Release* `v1.0-entrega-TT2` de este repositorio.

## Cómo reproducir el entrenamiento y la evaluación

1. Abre `entrenamiento_yolov8.ipynb` en Google Colab con entorno de GPU.
2. Guarda la llave de Roboflow en los secretos de Colab con el nombre `ROBOFLOW_KEY`.
3. Ejecuta las celdas en orden. La variable `VERSION` elige la versión del conjunto (2 para el modelo final) y cada sección indica qué tabla o figura del reporte produce.
4. Las cifras del reporte se obtuvieron con la semilla 42; las semillas 7 y 123 se usan para medir la variación.

## Entorno

- Python 3.13.16 (Google Colab, GPU T4)
- Ultralytics 8.4.211 en la comparación de estrategias, 8.4.212 en el modelo final y 8.4.220 en la versión 3 del conjunto, las semillas adicionales y las evaluaciones posteriores
- Prototipo: macOS 26.6.2, Ultralytics 8.4.220, voz del sistema mediante `pyttsx3`

## Uso del prototipo

Descarga `best_v2_final.pt` del *Release* y colócalo junto a `prototipo_voz.py`.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r prototipo/requirements.txt
python prototipo/prototipo_voz.py --probar-voz
python prototipo/prototipo_voz.py --pesos best_v2_final.pt --camara --dispositivo cpu --registro sesion.csv
```

Con la barra espaciadora se toma una foto y el sistema anuncia los billetes y el monto; con `Q` se sale. Configuración: confianza 0.25, IoU 0.70, supresión por contención 0.80 y aviso de baja certeza por debajo de 0.50.

## Recomendación de uso

El sistema funciona mejor con los billetes separados, sin encimarlos y sin cubrirlos con la mano. Con billetes muy encimados tiende a omitir piezas y anunciar un monto menor al real; con luz insuficiente se abstiene y pide mejorar la iluminación.

## Cómo citar

```bibtex
@techreport{guzman2026billetes,
  author      = {Guzmán Hernández, Luis Ervey},
  title       = {Reconocimiento y Conteo de Billetes Mexicanos mediante Fine-Tuning de YOLOv8
                 Enfocado a la Asistencia de Personas con Discapacidad Visual},
  institution = {Instituto Politécnico Nacional, UPIIT},
  type        = {Trabajo Terminal TT2026-2\_IA16},
  year        = {2026},
  url         = {https://github.com/Luis-Ervey/billetes-mexicanos-yolov8}
}
```
