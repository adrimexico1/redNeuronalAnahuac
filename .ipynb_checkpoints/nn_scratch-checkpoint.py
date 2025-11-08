from scipy import stats

class capa():
  def __init__(self, n_neuronas_capa_anterior, n_neuronas, funcion_act):
    self.funcion_act = funcion_act
    self.b  = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, size= n_neuronas).reshape(1,n_neuronas),3)
    self.W  = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, size= n_neuronas * n_neuronas_capa_anterior).reshape(n_neuronas_capa_anterior,n_neuronas),3)
# print ('nn with numpy')

import numpy as np
import math
# import matplotlib.pyplot as plt


sigmoid = (
  lambda x:1 / (1 + np.exp(-x)),
  lambda x:x * (1 - x)
  )

rango = np.linspace(-10,10).reshape([50,1])
datos_sigmoide = sigmoid[0](rango)
datos_sigmoide_derivada = sigmoid[1](rango)
#print(rango)
#print(datos_sigmoide)
#print (datos_sigmoide_derivada)

#Cremos los graficos
# fig, axes = plt.subplots(nrows=1, ncols=2, figsize =(15,5))
# axes[0].plot(rango, datos_sigmoide)
# axes[1].plot(rango, datos_sigmoide_derivada)
# fig.tight_layout()

def derivada_relu(x):
  x[x<=0] = 0
  x[x>0] = 1
  return x

relu = (
  lambda x: x * (x > 0),
  lambda x:derivada_relu(x)
  )

datos_relu = relu[0](rango)
datos_relu_derivada = relu[1](rango)


# Volvemos a definir rango que ha sido cambiado
rango = np.linspace(-10,10).reshape([50,1])

# Cremos los graficos
# plt.cla()
# fig, axes = plt.subplots(nrows=1, ncols=2, figsize =(15,5))
# axes[0].plot(rango, datos_relu[:,0])
# axes[1].plot(rango, datos_relu_derivada[:,0])
# plt.show()


# Numero de neuronas en cada capa. 
# El primer valor es el numero de columnas de la capa de entrada.
neuronas = [2,4,8,1] 

# Funciones de activacion usadas en cada capa. 
funciones_activacion = [relu,relu, sigmoid]


red_neuronal = []

for paso in range(len(neuronas)-1):
  x = capa(neuronas[paso],neuronas[paso+1],funciones_activacion[paso])
#   print(x.W.shape)
#   print(x.W)
#   print(x.b.shape)
#   print(x.b)
#   print(x.funcion_act)
  red_neuronal.append(x)

# print(red_neuronal)

X =  np.round(np.random.randn(20,2),3) # Ejemplo de vector de entrada

# z = X @ red_neuronal[0].W
# print(X)
# print(red_neuronal[0].W)

# print(z)
# print(red_neuronal[0].b)

# z= z + red_neuronal[0].b
# print(z)

# a = red_neuronal[0].funcion_act[0](z)
# print(a)

output = [X]
print(X.shape)
print(X)

for num_capa in range(len(red_neuronal)):
  z = output[-1] @ red_neuronal[num_capa].W + red_neuronal[num_capa].b
  a = red_neuronal[num_capa].funcion_act[0](z)
  output.append(a)
  print(a.shape)
  print(a)

# print(output[-1])
def mse(Ypredich, Yreal):

  # Calculamos el error
  x = (np.array(Ypredich) - np.array(Yreal)) ** 2
  x = np.mean(x)

  # Calculamos la derivada de la funcion
  y = np.array(Ypredich) - np.array(Yreal)
  return (x,y)

from random import shuffle

Y = [0] * 10 + [1] * 10
print(Y)
shuffle(Y)
print(Y)
Y = np.array(Y).reshape(len(Y),1)

error=mse(output[-1], Y)[0]

print(error)