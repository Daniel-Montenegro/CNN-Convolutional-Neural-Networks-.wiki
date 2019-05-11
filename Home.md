# **Aprendiendo CCN desde cero.**

*En este wiki se pretende mostrar un proceso de aprendizaje en el área del machine y deep learning, enfocándonos en las CNN. 
Este wiki también pretende dar un camino en el proceso de aprendizaje en estas áreas.

## Introducción

Las redes neuronales convolucionales (CCN) son una herramienta que busca reproducir los análisis y decisiones que puede tomar el cerebro humano. Se basa en poder detectar dígitos y figuras. 

Las CNN son inspiradas en las redes neuronales biológicas, en especial en las neuronas que se encuentran en la corteza visual. las redes neuronales artificial básicas están constituidas por inputs, autputs y capas:

* El input es la señal de entrada, introduce los valores a las primeras capas que van hacer un aprendizaje. El input es la imagen que se desea identificar. 
* Las Capas son las regiones donde se realiza el aprendizaje, son las que re escalan la imagen, particionan, selecciona y guardan y realizan el cálculo para el entrenamiento y posterior aprendizaje. Se conoce un tipo de capas que se denominan capas ocultas las cuales solo indican que están en el interior de la primera y última capa.
* El output es la señal de salida, es el resultado después del aprendizaje. 

![Perceptron](https://cdn-images-1.medium.com/max/1600/1*_Zy1C83cnmYUdETCeQrOgA.png)

De una forma muy primordial se toma que una neurona se asemeja a perceptron. La agrupación de perceptrones constituyen una capa y de la superposición de estas capas se construye las redes neuronales. Ver figura ([Estructura Neural network]) 

![Estructura Neural network](https://lh3.googleusercontent.com/-0tZPMRmfk28/WcjGe9llJ1I/AAAAAAAAAc8/TqGUiIaGrVkge3sztuS2qClRnYh3v6MyACLcBGAs/s0/dnn.png)

Los procesos de aprendizaje se pueden dividir en aprendizaje supervisado y no supervisado. 

Las CNNs son arquitecturas que presentan un aprendizaje no supervisado. presentan una mayor eficiencia que el otro tipo de redes. La eficiencia y poder de las CNN viene de aplicar capas convulacionales, esto en cristiano quiere decir que aplica un kernel a los datos que pasan por esa capa extrayendo los valores más relevantes de los datos (ver cap capas convolucionales). Otra 

## Estructura 
