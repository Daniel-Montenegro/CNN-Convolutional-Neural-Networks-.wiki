En este documento se presentaran los resultados obtenidos de hacer una combinación entre las estructuras de MXNET y TensorFlow (TF) buscando optimizar el aprendizaje.

Durante los procesos de aprendizaje se determino que una forma de optimizar y dar un buen resultado en la identificación de etiquetas es por medio de hibridar TF y MXNET. Se tiene que MXNET hace cálculos de manera muy rápidos y permite manejar a antojo la GPU, TF no es tan permisivo en el uso de la GPU, no es tan rápido pero da una certeza y puntuación muy buena en los entrenamientos. 

Con este propósito pretendemos unir las dos backend y obtener la mejor respuesta del entrenamiento, tanto en el ámbito del tiempo de procesamiento como en la certeza. Lamentablemente no se encuentra una forma de poder realizar dicho propósito, las dos arquitecturas no presentan estructuras en común. 

