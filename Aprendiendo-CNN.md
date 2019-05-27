# **Aprendiendo CCN desde cero.**

En este wiki se pretende mostrar los pasos requeridos en el proceso de enseñanza del machine y deep learning (ML y DL), dirigido al desarrollo y comprensión de las  CNNs. Los pasos que se mencionaran indican los temas, lecturas y actividades realizadas para dicho aprendizaje. Por tanto se quiere brindar herramientas que ofrezcan un camino más "ligero" y optimo, el cual repercuda en un proceso de aprendizaje cómodo y dirigido a este tema en especial.

*Palabras claves:  CNN, machine learning, deep learning, convolución, pooling, perceptron, red neuronal, overfitting.*

## Introducción

Las redes neuronales convolucionales (CCN) son una herramienta que busca reproducir los análisis y decisiones que puede tomar el cerebro humano. Se basa en poder detectar dígitos y figuras. 

Las CNN son inspiradas en las redes neuronales biológicas, en especial las neuronas que se encuentran en la corteza visual. Las redes neuronales (RN) artificial básicas están constituidas por inputs, outputs y capas:

* El input es la señal de entrada, introduce los valores a las primeras capas que van hacer un aprendizaje. El input es la imagen que se desea identificar. 
* Las Capas son las regiones donde se realiza el aprendizaje, son las que re escalan la imagen, particionan, selecciona, guardan y realizan el cálculo para el entrenamiento y posterior aprendizaje. Se denomina capa ocultas a las cuales están en el interior de la capa de input y output.
* El output es la señal de salida, es el resultado después del aprendizaje. 


![Perceptron](https://cdn-images-1.medium.com/max/1600/1*_Zy1C83cnmYUdETCeQrOgA.png)

De una forma muy primordial se toma que una neurona se asemeja a perceptron, en donde la agrupación de perceptrones constituyen una capa y de la superposición y conexión de estas capas se construye las redes neuronales. Como se ve en la siguiente figura ([Estructura Neural network]).

![Estructura Neural network](https://lh3.googleusercontent.com/-0tZPMRmfk28/WcjGe9llJ1I/AAAAAAAAAc8/TqGUiIaGrVkge3sztuS2qClRnYh3v6MyACLcBGAs/s0/dnn.png)

Los procesos de aprendizaje se pueden dividir en aprendizaje supervisado y no supervisado. 

> Aprendizaje supervisado: Este aprendizaje se basa en poder predecir el mejor resultado a partir de unos datos de entrada y una serie de datos de testeo que sirven como ejemplo los cuales permiten dar una mejor respuesta. 

> Aprendizaje no supervisado: A diferencia del aprendizaje supervisado este tipo de aprendizaje no tiene información y conocimiento a priori. Es capaz de dar un resultado solo a partir de los datos de entrada.

Las CNNs son arquitecturas que presentan un aprendizaje tanto supervisado como no supervisado, dependiendo de la red. Presentan una mayor eficiencia que el otro tipo de redes. La eficiencia y poder de las CNN viene de aplicar capas convulacionales, esto en cristiano quiere decir que aplica un kernel a los datos (imágenes que a su vez se pueden representar como una matriz) que pasan por esa capa extrayendo los valores más relevantes de los datos (ver cap capas convolucionales). Otro carácter especial es el submuestreo, el cual se basa en aplicar un kernel reduce el tamaño de la matriz de datos. 

En teoría las CCN son un estudio de "ensayos", de tantear cómo y cuál sería la forma de reducir el error del entrenamiento y obtener un buen resultado. Sin dejar de lado de que existe una teoría robusta del  funcionamiento de este tipo de redes. El resultado final de un entrenamiento en una red neuronal (RN) va depender de una gran variedad de parámetros (activación, optimización, perdida, etc), cuya selección y ubicación en la red podrá mejorar o empeorar el resultado final.


# Construyendo una CNN

Lo primero que se debe tener claro es conocer cómo está constituido una RN, indagar por sus componentes y las funciones que cada una de ellas. En el proceso se comenzó con una red muy sencilla que hacía regresiones lineales, después se planteo poder clasificar una serie puntos en el espacio, donde el objetivo era decir que puntos estaban por encima y por debajo de una función gaussiana en 3D. Posteriormente se empezó a trabajar ya con CCN básicos (LeNet-5 y VGG).

> En el siguiente link se puede observar las redes que se han construido ([Repositorio_Ejemplos](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-)).

En este sección mostraremos las partes fundamentales de CCN y como funciona, permitiendo desarrollar una idea general para la construcción de una RN básica. Además se mostraran los parámetros más relevantes que se usan en las RN de identificación de dígitos e imágenes.


## Estructura CNNs

En búsqueda desenmarañar la arquitectura de las CNN, miremos primero las partes más externas. Como parte importante están las capas "ocultas" que está constituidas principalmente por tres tipos de capas:

> Capas convolucionales: Aplica un kernel a los datos de entrada (input) con el objetivo de tomar las señales más relevantes. 

> Capas Submuestrelo (Pooling): Aplica kernel sobre los datos de entrada para reducir el tamaño de matriz de datos.

> Capas (Fully-Connected): Es la capa encargada de conectar todos los outputs de las capas anteriores a ella y asigna el puntaje a cada output a partir de una función de activación que dará como resultado la clasificación.

![CNN scheme general](https://upload.wikimedia.org/wikipedia/commons/thumb/6/63/Typical_cnn.png/614px-Typical_cnn.png)

Ahora nos podemos preguntar de que manera están constituidas las capas y cómo es que funcionan.

### Perceptron

El perceptron un concepto fundamental para el diseño y entendimiento de cualquier RN. Fue un modelo presentado por Frank Rosenblatt en 1955 aproximadamente. 
Como ya se mencionó, el perceptron es una unidad que a partir de un conjunto de valores de entrada *xi* (input)  realiza una operación que da como resultado un valor de salida  (output). Los valores de entrada *xi* están sopesado con un peso *W*. El valor de *W* en cada valor i-esimo del input indica la importancia de ese valor. Las operaciones que dan como resultado el output está dada por

![perceptron ](https://wikimedia.org/api/rest_v1/media/math/render/svg/c27b30e07934b4fc8f346ec6fafd5b077d0d4efc) 

donde *__w__* indica la matriz de pesos, *__x__* los inputs y *b* el sesgo (bias) definido por uno.

El output además está determinado por otro parámetro el cual es conocido como el sesgo (*bias*) o el valor límite *b*. Este se puede entender como una cota que yo le asigno al perceptron a la hora de mostrar output, es como un parámetro de control. 

Como se mostró en la figura [Perceptron]() **Organizar las referencias**

Cuando se agrupa una serie de perceptrones se obtiene una capa. Cada perceptron puede estar conectado a cada salida de la capa anterior (red densa), o se puede asociar una conexión específica para cada perceptron. Esto depende de la necesidades de la red. Algo que se debe visualizar en las RN es su estructura secuencial, la complejidad del problema que se quiera solucionar implicará romper con ello, haciendo que el proceso de entrenamiento tenga que devolverse hacia capas de atrás y adelante (estructura funcional) rompiendo el concepto de secuencial. 

![Red recurrente](https://developer.ibm.com/developer/articles/cc-cognitive-recurrent-neural-networks/images/figure2.png)

### Pesos 

Los pesos son parámetros muy relevantes en el diseño de RN, como ya se mencionó anteriormente los pesos son los indicadores de importancia de cada entrada y de este depende el entrenamiento. El sentido de decir que una RN está siendo entrenada está basada en la idea de poder variar los pesos y "adaptarlos".  El entrenamiento o el aprendizaje que se realiza en una RN es la forma en como modificar los pesos de cada input para que de una respuesta esperada. En la actualidad hay muchas formas de obtener pesos, los cuales se presentaran más adelante.

### Una idea burda de entrenamiento

Basándonos en la idea de entrenar una RN que clasifica números escritos a mano del 0 al 9. Supongamos que al construir nuestra red tenemos que el dígito de entrada es un 4 pero la RN lo reconoce como un 9, entonces que es lo que pasa y que se debe hacer:

* Lo que puede estar ocurriendo es que alguna de las las conexiones no está reconociendo bien la forma circular del "9", entonces lo que se puede hacer:

  - Cuando se tiene redes que identifican números, estas redes tienen en su interior capas que se encargan de detectar si la imagen de entrada tiene curvas o no. Entonces en nuestro problema posiblemente debe estar pasando que los pesos que están siendo asignados en esas entradas no son los apropiados, de pronto se le da más importancia a las formas rectangulares. La posible solución sería asignar mayor peso a las neuronas que detectan formas curvas, para así se pueda reconocer los números con curvas. Se le debe poner un cambio **ΔW**, como se muestra en la siguiente figura.

![aprendizaje_primera_idea](http://neuralnetworksanddeeplearning.com/images/tikz8.png)
imagen tomada de (http://neuralnetworksanddeeplearning.com/chap1.html)

Que pasa ahora si ocurre lo contrario, que se entre un "9" y se detecte un "4", debe haber un problema de nuevo con las capas o neuronas que reconocen las rectas y por tanto debo cambiar los pesos. Entonces ¿ cómo hago para poder hacer que la misma red obtenga los pesos adecuados para saber si el dígito tiene curva o no ? Este es el problema que da pie al entrenamiento o aprendizaje, hacer que la misma estructura reconozca que peso deba tomar o no para poder dar con el resultado esperado. Más adelante se mostraran los métodos y cómo funciona el calculo de los pesos en las redes.

### Partes de una CNN

Cómo se menciono anteriormente las CNNs se dividen en capas, donde la transferencia de información entre capas está dada por el valor de los pesos a cada valor de salida calculado por la capa anterior. 

* **Capa convolucional:**
Una capa convolucional realiza un filtrado a  cada  matriz que entra a la capa. Este filtrado solo deja pasar los valores más relevantes, haciendo que la dimensión de los datos de entrada sea menor. Este filtrado se hace usando un kernel como se ve en la siguiente figura. 

![CNN ](https://mlnotebook.github.io/img/CNN/convSobel.gif)

En ella se ve que el kernel es una matriz que solo deja pasar el valor más relevante que está dentro del tamaño del mismo kernel, así reduciendo la dimensionalidad de la matriz resultante.

* **Capa submuestreo (Pooling):**
La capa se submuestreo se encarga básicamente en reducir de una forma gradual la dimensionalidad del valor de entrada. Esto se hace con el propósito de optimización en los calculos. Al igual que ocurre con la capa convolucional, esta capa también aplica un kernel que está definido por alguna función específica. El más conocido es el max-pooling, este se encarga de tomar el mayor valor que se encierra en el kernel, como se ve en la siguiente imagen. Para que el cambio de dimensionalidad no sea tan brusco se tomo un kernel 2x2. 

![Max-pooling](https://computersciencewiki.org/images/8/8a/MaxpoolSample2.png)

* **Capa de conexión (Fully-connect):**
La capa de conexión  es la ultima capa y es la responsable de dar el valor respuesta. En ella se tiene una capa densa que se encarga de conectar todas las neuronas de la última capa a una sola, la cual es al responsable de dar la respuesta final. 

Estas capas a su vez están acompañadas por otras capas o parámetros que ayudan a tener un buen resultado en el aprendizaje. Estas capas adicionales pueden proporcionan una robustes en el RN, lo cual implica que en la misma no ocurra un *overfitting*.

## Primeros pasos en el diseño de RN y CNN

### Keras

[Keras API](https://keras.io/) es una herramienta fenomenal para la construcción de RN escrita en código `python`. Esta librería se encarga de diseñar contenido que permite crear RN profundas de alto nivel de una manera "sencilla", permitiendo correr [TensorFlow](https://www.tensorflow.org/learn), [MXNET](https://mxnet.apache.org/versions/master/faq/index.html), [Theano](http://deeplearning.net/software/theano/). 
Keras se enfoca en una sintaxis lo más sencillo posible.

Keras esta diseñado de una manera tal que uno define un `modelo` y a este se le van agregando capas (convolucional, submuestreo (`pooling layer`), densas, etc). Esto hace que construir las RN sea como un "armatodo", tu mismo construyes la arquitectura. Cada capa contiene funciones o parámetros definidos (optimizadores `optimizer`, función de perdida `loss`, etc). Cada parámetro tiene una lista de "tipos", los cuales se seleccionan dependiendo del objetivo de la red y de ensayar (tanteo y error).  Además de construir la RN se debe entrenar la misma, para ellos se agrega al modelo una función que compile la red (`compile`), que la entrene (`fit`) y que compare los resultados de los datos de entrenamiento y los datos de testeo (`score`). Más adelante se tratará con aquello que tiene que ver con los datos de entrenamiento (**data train**) y los datos de comparación o testeo (**data test**). 


Keras permite diseñar RN de forma secuencial y funcional. 

> Una RN `Secuencial` es aquella que está constituida de una forma lineal, los cálculos y procesos en las capas se realizan de una forma consecutiva en el orden en que se agregan las capas, como una "`secuencia`". En keras la forma de decir que se va usar una RN `Secuencial` es definiendo el `modelo = Secuencial()`, un ejemplo es la red `VGG16`. Para poder hacernos una idea miremos el siguiente código:

#### Mi primer código en `keras`
```
#Primero carguemos el modelo con el que vamos a trabajar 
from keras.models import Sequential

model = Sequential()         #definomos el modelo

#Cargamos posteriormente las capas que se van usar
from keras.layers import Dense

#Como queremos construir la red agreguemos las capas con .add()

model.add(Dense(units=64, activation='relu', input_dim=100)) 
"""
Se agrega una capa densa, con uan funcion de activacion 'relu'
El numero de unidades de salida de la capa es 64 y de entrada 100
"""
model.add(Dense(units=10, activation='softmax')) 
"""
Esta capa densa funciona tiene como funcion de activacion 'softmax', usada
principalmente en la capa final que da el valor final para la clase
Tiene una salida de 10 unidades osea que se tiene 10 clases para clasificar
"""
#Como ya se termino la red se procede a compilarla, para ello se usa .complile()
model.compile(loss='categorical_crossentropy',
              optimizer='sgd',
              metrics=['accuracy'])
"""
Se debe explicar
"""
#Despues de compilar se debe entrenar la red, para ello se usa .fit()
model.fit(x_train, y_train, epochs=5, batch_size=32)
"""
Falta explicar lo de x_train y y_train
"""
#y por ultimo miramos la prediccion con .predict y mirar la puntuacion del entrenamiento
#con .evaluate()
classes = model.predict(x_test, batch_size=128)
score = model.evaluate(x_test, y_test, verbose=0)
```

> Cuando se desea construir RN más complejas y de mejor rendimiento se usan RN funcionales. Estas a diferencia de las `Secuenciales` permite que en entrenamiento o cálculos pueda saltarse capas o tomar capas que se entrenan o tienen entradas diferente a la capa que está realizando la capa inicial. Se podría decir que cualquier RN se podría hacer `funcional`  pero no sería eficiente y complicaría mucho el código. A continuación se mostrará un ejemplo de una red funcional: 

[Ejemplo RN funcional](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/LeNet-5-funtional.ipynb)

Para un mayor entendimiento del funcionamiento y sintaxis de [`keras`](https://keras.io/models/about-keras-models/) se recomienda visitar el sitio web. 

# Ejemplos

* **Regresión (ajuste):** [Primer ejemplo (regresión lineal)](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/Primer_ejemplo_uso_keras.ipynb)


* **Clasificación sencilla**: [Tercer ejemplo (Clasificación)](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/Tercer_ejemplo_uso_keras.ipynb)

## Reconocimiento de dígitos y imágenes

El reconocimiento de imágenes es un problema fundamental en los procesos de ML y DL. Lo que se hace generalmente en las CNN es clasificar imágenes y si es posible decir a que se parece. En este trabajo se mostrar una construcción evolutiva, yendo en dirección de aumentar la complejidad y poder resolver problemas más difíciles. Cómo primera parte se mostrará la elaboración de un CNN que detecte dígitos, la cual sera LeNet-5 que es conocido como el "hola mundo" en las CNNs. Después, necesidad de poder reconocer formas y objetos en imágenes nos permitirá mostrar la siguiente CNN, la cual es más compleja en comparación con LeNet-5. Dicha CNN es VGG. 

* **LeNet-5:** Es una CNN de naturaleza secuencial (se puede construir como funcional), diseñada especialmente para la detección de números escritos a mano. ... . Su arquitectura esta diseñada de la siguiente manera:

  - Imagen de entrada 32x32
  - Capa convolucional 5x5 y 6 mapas caracteristicos 28x28
  - Capa de submuestreo (averange Pooling) 2x2
  - Capa convolucional 5x5 y 16 mapas característicos 
  - Capa de submuestreo (averange Pooling) 2x2
  - Capa densa (Fully connected) de 120 neuronas
  - Capa densa (Fully connected) de 84 neuronas
  - Capa densa (Fully connected) de 10 neuronas

La arquitectura se puede observar en la siguiente imagen.

![LeNet-5](https://cdn-images-1.medium.com/max/2400/1*1TI1aGBZ4dybR6__DI9dzA.png)

 __Ejemplos__ 

* [LeNet-5](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/LeNet-5.ipynb)

* [LeNet-5 con ruido](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/LeNet-5-with-noise.ipynb) (*Este ejemplo contempla la introducción de ruido aleatorio en las imágenes*)

* [LeNet-5 ruido linea](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/LeNet-5-with-noise-line.ipynb)

* **VGG16:**Ha diferencia de LeNet VGG16 es una RN más compleja, contiene más capas convolucionales pero tiene el mismo número de clases (son 10 tipos de objetos). Al tener imágenes en RGB se debe.....

![VGG-16](https://neurohive.io/wp-content/uploads/2018/11/vgg16-1-e1542731207177.png)

__Ejemplos__

* [VGG-16 usando Cifar10](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/VGGNet-CIFAR.ipynb)

* [VGG-16 usando Mnist](https://github.com/Daniel-Montenegro/CNN-Convolutional-Neural-Networks-/blob/master/VGGNet_Mnist.ipynb)


## ¿ Cómo lidiar con el overfitting ?

Este es uno de los mayores problemas en el aprendizaje de cualquier RN, por eso es de vital importancia conocer y saber como mitigar su impacto. El overfitting se da cuando en la RN no se tiene aprendizaje correcto, donde para un conjunto de datos puede ajustar muy estrechamente, pero cuando va ajustar otro conjunto de datos se basa en el ajuste anterior de una manera muy igual y por tanto no realiza un ajuste adecuado. Esto puede ocurrir porque la RN se memoriza los pesos de una imagen o capa en particular (los pesos quedan almacenados en el kernel de python) y al usarlos posteriormente para otro tipo de imagen o la posterior capa mostrará una respuesta incorrecta. [revisar]

![Overfitting](http://www.cs.us.es/~fsancho/images/2016-12/overfitting.jpg)

A continuación se mostraran diversas formas de contrarrestar este odioso problema y darle más robustez a nuestra RN:

### Dropout 
El `Dropout` es una forma de darle robustes a la RN. El `Dropout` consiste primordialmente en darle una aleatoriedad al número de neuronas que se entrenan en cada capa. Esta función excluye una cantidad de neuranas en la capa seleccionada, donde el número de neuronas excluidas viene dada por una probabilidad *p*, los entrenamientos solo se realizan con las neuronas no seleccionadas, ver siguiente figura. `Dropout` permite así ahorrarse el problema de que la red esté memorizando los pesos y adaptándose a un conjunto de datos en particular.

![Dropout](https://qph.fs.quoracdn.net/main-qimg-94a1d5e149ab864bfa20ef7e5242777d.webp)

### Batch Normalization

El Batch Normalization (BN) es uno de los procesos que deben tener presente en el análisis de datos en general. Este busca mejorar los resultados de los entrenamientos tratando de controlar el valor de la covarianza. En las RN el BN se realiza por secciones o lotes, en los cuales se busca ajustar las medias y la covarianza de los valores de entrada en cada capa. 

El BN se realiza sobre un conjunto de *k* valores de entrada, a los cuales se normalizan cada valor de la siguiente manera:

![BN](https://wikimedia.org/api/rest_v1/media/math/render/svg/b86d79237a838a54a669920e9a35b46564b3cbbf)  

donde se tiene que

 ![BN 1](https://wikimedia.org/api/rest_v1/media/math/render/svg/cd0d3984435337cf2f54a8a37a8b59a2c9be3962) , ![BN 2](https://wikimedia.org/api/rest_v1/media/math/render/svg/ee0c29a63307bef096890d6afa3022f9a1ceb1b1)

Como resultados importantes del BN se tiene que reducen el cambio de la covarianza interna y reduce la dependencia de los gradientes sobre la escala de los parámetros iniciales.


[Sacado del articulo *Recent_Advances_in_Convolutional_Neural_Networks*]

## Data Set

Para poder realizar un buen aprendizaje es necesario un buen conjunto de datos que permita una comparación adecuada. Para las CNN existe un conjunto de datos (data set) que varían dependiendo del tipo de red o del objetivo de la red. Los data set pueden ser obtenidos de forma libre o paga, `keras` dentro de sus aplicaciones contiene una serie de data sets (Cifar10, Cifar100, Mnist, Fashion) los cuales son libres. Por otra parte amazon también cuenta con una gran cantidad de data set pero con costo. Hablemos un poco de los data set que conozco y he trabajo:

* **[Mnist](http://yann.lecun.com/exdb/mnist/):** Es un data set que contiene dígitos del 0 al 9, los cuales fueron escritos mano. Los datos fueron tomados por la empresa de correos de Estados Unidos. Los dígitos son números escritos por niños de escuela. Contiene 60000 imágenes para entrenamiento y 10000 para testear, todas ellas centradas y normalizadas. Mnist es el primer data set que debería enfrentarse las personas cuando están aprendiendo sobre ML, el cual es usado en la CCN `LeNet-5`. Este data set puede ser cargado desde `keras` (`from keras.datasets import mnist`)

* ![Mnist example](https://upload.wikimedia.org/wikipedia/commons/2/27/MnistExamples.png)

* **Fashion Mnist:** Es un data set que en vez de tener dígitos tiene imágenes de prendas de ropa, también tiene 10 tipos de prendas (labels). El tamaño de las imágenes es 28x28 dados en escala de grices las cuales están centradas y normalizadas. Al igual que Mnist contine 60000 imágenes para entrenamiento y 10000 para testear.
>  Etiquetas:
0 T-shirt/top
1 Trouser
2 Pullover
3 Dress
4 Coat
5 Sandal
6 Shirt
7 Sneaker
8 Bag
9 Ankle boot 

* ![fashion mnist](https://appliedmachinelearning.files.wordpress.com/2018/12/Fashion_MNIST_samples-1.png?w=640) 

* **[Cifar10](https://www.cs.toronto.edu/~kriz/cifar.html):** Es el data set escogido para redes Un poco más complejas que LeNet, Esta cuanta con 60000 imágenes a color (RGB) las cuales tienen un tamaño 32x32, además se tienen diez tipos de objetos (etiquetas o clases). De este número de imágenes 50000 son para entrenar y 10000 para testear. Este data set puede ser cargado desde `keras` (`from keras.datasets import cifar10`). 

![Cifar10](https://cdn-images-1.medium.com/max/1200/1*SZnidBt7CQ4Xqcag6rd8Ew.png)

## Calculo de los pesos

El correcto cálculo de los pesos define el resultado del entrenamiento. Han existido una variedad de métodos para el calculo del mismo, el más común es el **gradient descent**, el cual consiste en minimizar la función de costo. En resumidas palabras el objetivo del **gradient descent** es encontrar los pesos para el cual la función de costo es mínima.

Por lo general la función de costo se define como el error asociado en el entrenamiento, y se define de la siguiente manera para el Mean Squared Error (MSE):

![Funtion cost](https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRMREy6afPTTTdHTv89hRfqy_B4pFrVlD6_voYdq_66bEobT5AUGQ)

donde ŷ es el valor predecido, y es el valor esperado y m es el número de ejemplos del dataset 

![Gradient Descent](https://cdn-images-1.medium.com/max/1600/1*UUHvSixG7rX2EfNFTtqBDA.gif)

La gráfica anterior nos muestra cómo es el proceso para obtener los pesos óptimos (*gradient descent*). Se calcula la derivada en cada punto de la función de costo y se busca cual cumple con un mínimo local. 

### Back-propagation 
***

![Back-Propagation](https://www.nnwj.de/uploads/pics/1_2-backpropagation-net.gif)

El Back-propagation (BP) es una de las formas más eficientes de calcular pesos, además es un proceso basado matemáticamente de un proceso físico.  Este formalismo es inspirado en la teoría optimazación de control. La cual hace uso de los multiplicadores de Lagrange y es el método matemático usado para describir el BP [Y. Le Cun, 1988]. 

Siguiendo lo que nos presenta [Y. Le Cun, 1988], tenemos lo siguiente:

Al usar la representación matemática del Lagrangiano se hace uso de la suma de funciones objetivos. El algoritmo de BP son muy eficientes en el proceso de aprendizaje para multuples capas. El problema fundamental que se que se pretende solucionar es la evolución de la influencia de un parámetro sobre una función cuya computación envuelve severos pasos elementales. 

Con el objetivo de encontrar el valor de los pesos se busca minimizar la función de costo. Para ello se calcula la derivada en varias variables del Lagrangiano. 

Ecuación de la derivada del Lagrangiano \nabla L (W,X,B) = 0 ---> condición de mínimo 

Donde W es la matriz de pesos, X es la matriz de valores de entrada y B es el termino de contraste (Describe la estructura de la red)

La derivada se realiza a las tres variables del Lagrangiano (W,X,B) y cada una implica una condición para minimizar la función objetivo L(W,X,B).

Como se ve en la siguiente figura el BP es un proceso de ir hacia adelante y atrás. El proceso de trabaja calculando los pesos para la capa que sigue, una vez se está en la capa que sigue se evalúa el "gradiente" y se re calculan los pesos con respecto a la capa anterior y se modifica el valor de los pesos. Esto ocurre para todas las capas, re-calculando los pesos en cada capas.

![Back propagation](https://www.researchgate.net/profile/Morteza_Esfandyari/publication/241741756/figure/fig2/AS:298577172680729@1448197753779/Back-propagation-multilayer-ANN-with-one-hidden-layer.png)

