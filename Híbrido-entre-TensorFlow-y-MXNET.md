![mxnet vs TF](https://www.lohika.com/wp-content/uploads/2018/08/mxnet-tensorflow.jpg)

En este documento se presentaran los resultados obtenidos de hacer una combinación entre los frameworks MXNET y TensorFlow (TF) buscando optimizar el aprendizaje.

Durante los procesos de aprendizaje se determino que una forma de optimizar y dar un buen resultado en la identificación de etiquetas es por medio de hibridar TF y MXNET. Se tiene que MXNET hace cálculos de manera muy rápidos y permite manejar a antojo la GPU, TF no es tan permisivo en el uso de la GPU, no es tan rápido pero da una certeza y puntuación muy buena en los entrenamientos. 

Con este propósito pretendemos unir las dos backend y obtener la mejor respuesta del entrenamiento, tanto en el ámbito del tiempo de procesamiento como en la certeza. Lamentablemente no se encuentra una forma de poder realizar dicho propósito, las dos arquitecturas no presentan estructuras en común. 

Los mismos procesos de asignación en memoria y la realizan de operaciones presentan un problema fatal a la hora de combinar estos dos frameworks. El problema radica en el proceso de calcular el gradiente, ....

Acá sería poner el problema que encontró Sheryl 

Para ver si el problema que se presentaba con la hibridación era por un error en el código o por una posible incopatibilidad entre mxnet y TF. 

Usando dos CNN muy conocidas y básicas (LeNet-5 y VGG) se realizo lo siguiente:

* Se entreno la red y se almacenaron los pesos y el modelo. Se corren las redes con dos **backend** (`mxnet` y `tensor flow`). Se corre `LeNet-5` y `VGG-16` con cada *backend*.

Editando el `backend`
```
{
    "floatx": "float32",
    "epsilon": 1e-07,
    "backend": "tensorflow",
    "image_data_format": "channels_first"
}
```

Guardar el modelo y pesos
```
model.save("model_VGG16_mnist_adadelta_mxnet.h5")
```

```
model.save_weights("model_VGG16_CIFAR10_adadelta.h5")
```

* Una vez se hayan entrenado la red y guardado los pesos y modelos. Ahora la red va a cargar el modelo (ya no se usa la red que se creo) y se entrena con dicho modelo.

```
model = Model("model_VGG16_CIFAR10_adadelta.h5")
```
