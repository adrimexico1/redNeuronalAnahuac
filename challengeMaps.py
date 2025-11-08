# excel demo
# https://docs.google.com/spreadsheets/d/1GABf2jSFXd5rvPxJSTVoMK_ooPmykxpk1KZDDZ9_Dbg/edit?usp=sharing

from scipy import stats
import numpy as np
import math
import matplotlib.pyplot as plt
import random
import pandas as pd

sigmoid = (
  lambda x:1 / (1 + np.exp(-x)),
  lambda x:x * (1 - x)
  )

def derivada_relu(x):
  # IMPORTANTE: copiamos para no modificar la activación original
  x = x.copy()
  x[x<=0] = 0
  x[x>0] = 1
  return x

relu = (
  lambda x: x * (x > 0),
  lambda x:derivada_relu(x)
  )

def circulo(num_datos = 100,R = 1, minimo = 0,maximo= 1):
  pi = math.pi
  r = R * np.sqrt(stats.truncnorm.rvs(minimo, maximo, size= num_datos)) * 10
  theta = stats.truncnorm.rvs(minimo, maximo, size= num_datos) * 2 * pi *10
  x = np.cos(theta) * r
  y = np.sin(theta) * r

  y = y.reshape((num_datos,1))
  x = x.reshape((num_datos,1))

  # Vamos a reducir el numero de elementos para que no cause un Overflow
  x = np.round(x,3)
  y = np.round(y,3)

  df = np.column_stack([x,y])
  return(df)


def mse(Ypredich, Yreal):
  # Calculamos el error
  x = (np.array(Ypredich) - np.array(Yreal)) ** 2
  x = np.mean(x)
  # Calculamos la derivada de la funcion
  y = np.array(Ypredich) - np.array(Yreal)
  return (x,y)


def entrenamiento(epoch, X, Y, red_neuronal, lr = 0.01):

  # ---------- FORWARD ----------
  # Output guardara el resultado de cada capa
  # En la capa 1, el resultado es el valor de entrada
  output = [X]
  for num_capa in range(len(red_neuronal)):
    z = output[-1] @ red_neuronal[num_capa].W + red_neuronal[num_capa].b
    a = red_neuronal[num_capa].funcion_act[0](z)
    #print(epoch)
    #if (epoch==0) or (epoch==-999):
      #print(epoch)
      #print(red_neuronal[num_capa].funcion_act[0]( np.array([-1, 1]) ))
      #print(X, X.shape)
      #print('w', red_neuronal[num_capa].W.shape)
      #print(red_neuronal[num_capa].W)
      #print('b', red_neuronal[num_capa].b.shape)
      #print(red_neuronal[num_capa].b)

      #print('z', z.shape)
      #print(z)
      #print('act ', num_capa)
      #print(a)
    # Incluimos el resultado de la capa a output
    output.append(a)

  # ---------- BACKPROP ----------
  # back es la lista de índices de capa, de última a primera
  back = list(range(len(output)-1))
  back.reverse()

  # Guardaremos el error de la capa en delta
  delta = []

  # También guardamos gradientes calculados para cada capa,
  # para actualizar al final (evita usar pesos ya modificados)
  grads_W = [None] * len(red_neuronal)
  grads_b = [None] * len(red_neuronal)

  # Variable temporal para pesos de la "capa siguiente"
  W_temp = None

  for capa in back:
    # Backprop #delta

    a = output[capa+1]
    #if (epoch==0) or (epoch==-999):
    #  print('activation', a)

    if capa == back[0]:
      x = mse(a,Y)[1] * red_neuronal[capa].funcion_act[1](a.copy())
      delta.append(x)
      if (epoch==0) and (epoch==-999):
        print('mse 0', x)
        #print('mse 01', mse(a,Y)[1] )
        #print('mse 02', red_neuronal[capa].funcion_act[1](a) )
        #print('mse 02', red_neuronal[capa].funcion_act[1](np.array([-2, -1, 0, 1, 2])) )

    else:
      if (epoch==0) and (capa == back[1]):
        print('function a ', a)
        print('delta', delta[-1])
        print('W_temp', W_temp)

      x = delta[-1] @ W_temp * red_neuronal[capa].funcion_act[1](a.copy())
      if (epoch==0) and (capa == back[1]):
        print('x ', x)

      delta.append(x)

 #       print('mse 2', x)

    # Calculamos gradientes para ESTA capa usando el delta recién calculado
    grads_b[capa] = np.mean(delta[-1], axis = 0, keepdims = True)
    grads_W[capa] = output[capa].transpose() @ delta[-1]

    # Preparamos W_temp para la siguiente iteración (capa previa)
    W_temp = red_neuronal[capa].W.transpose()

  # ---------- GRADIENT DESCENT ----------
  # Ahora sí, actualizamos pesos y biases usando los gradientes calculados
  for capa in back:
    red_neuronal[capa].b = red_neuronal[capa].b - grads_b[capa] * lr
    red_neuronal[capa].W = red_neuronal[capa].W - grads_W[capa] * lr

  return output[-1]


class capa():
  def __init__(self, n_neuronas_capa_anterior, n_neuronas, funcion_act):
    self.funcion_act = funcion_act
    self.b  = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, size= n_neuronas).reshape(1,n_neuronas),3)
    self.W  = np.round(stats.truncnorm.rvs(-1, 1, loc=0, scale=1, size= n_neuronas * n_neuronas_capa_anterior).reshape(n_neuronas_capa_anterior,n_neuronas),3)
    # self.b  = np.full((1,n_neuronas), 0.25).reshape(1,n_neuronas)
    # self.W  = np.full((1,n_neuronas * n_neuronas_capa_anterior), 0.75).reshape(n_neuronas_capa_anterior,n_neuronas)


N=150

# =========================
# 1. Grupo "Argentina" (Buenos Aires)
#    Centro aprox: lat -34.603, lon -58.382
# =========================
map_data_arg = pd.DataFrame(
    np.random.randn(150, 2) / [50, 50] + [-34.603, -58.382],
    columns=['lat', 'lon']
)

# =========================
# 2. Grupo "Portugal" (Lisboa)
#    Centro aprox: lat 38.722, lon -9.139
# =========================
map_data_lis = pd.DataFrame(
    np.random.randn(150, 2) / [50, 50] + [38.722, -9.139],
    columns=['lat', 'lon']
)

# =========================
# 3. Unir ambos datasets
# =========================
map_data_all = pd.concat([map_data_arg, map_data_lis], ignore_index=True)

# =========================
# 4. Construir X con lon primero (eje X), luego lat (eje Y)
# =========================
X = map_data_all[['lon', 'lat']].to_numpy()
X = np.round(X, 3)
print(X)

# Y = clase 0 para las primeras N filas (Argentina), clase 1 para las segundas N filas (Lisboa)
Y = [0] * N + [1] * N
Y = np.array(Y).reshape(len(Y),1)

neuronas = [2,4,8,1]
funciones_activacion = [relu,relu, sigmoid]
red_neuronal = []

for paso in list(range(len(neuronas)-1)):
  x = capa(neuronas[paso],neuronas[paso+1],funciones_activacion[paso])
  red_neuronal.append(x)
  #print('w')
  #print(neuronas[paso])
  #print(neuronas[paso+1])
  
  #print(x.W)
  #print('b')
  #print(x.b)
  #print('---')

error = []
predicciones = []

for epoch in range(0,500):
  ronda = entrenamiento(epoch, X = X ,Y = Y ,red_neuronal = red_neuronal, lr = 0.001)
  #print('-----')
  #print(ronda)
  #print(Y)
  predicciones.append(ronda)
  temp = mse(np.round(predicciones[-1]),Y)[0]
  #print(temp)
  #print('-----')
  error.append(temp)

print('===final Y1 =====')
print(predicciones[-1][0:N])
print('===final Y2 =====')
print(predicciones[-1][N:N*2])

# print(Y)
print('w')
print(red_neuronal[-1].W)
print('b')
print(red_neuronal[-1].b)
print('w')
print(red_neuronal[-2].W)
print('b')
print(red_neuronal[-2].b)
print('w')
print(red_neuronal[-3].W)
print('b')
print(red_neuronal[-3].b)

#epoch = list(range(0,1))
#plt.cla()
#plt.plot(epoch, error)
