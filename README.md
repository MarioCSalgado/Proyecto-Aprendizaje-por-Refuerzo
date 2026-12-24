# Agente humanoide en MuJoCo con aprendizaje por refuerzo

Proyecto del curso **Aprendizaje por Refuerzo** (Universidad de Concepción, 2025), profesor Julio Godoy. Trabajo en grupo: Mirko Peñailillo, Javier Reyes y Mario Salgado.

Comparamos tres algoritmos de aprendizaje por refuerzo profundo, **PPO**, **SAC** y **TD3**, implementados en PyTorch, para controlar un humanoide de 17 articulaciones en el simulador **MuJoCo** (`Humanoid` de Gymnasium). El objetivo era que el agente aprendiera a **mantener el equilibrio**, **caminar** y **resistir perturbaciones** como viento, suelo resbaladizo o pendientes.

## Métodos

| Algoritmo | Implementación |
|---|---|
| **PPO** (Proximal Policy Optimization) | Actor-crítico con política Tanh-Gaussiana, *clipping* (ε = 0.2), GAE (γ = 0.995, λ = 0.95), entornos vectorizados en paralelo, *early stopping* por divergencia KL y learning rate decreciente |
| **SAC** (Soft Actor-Critic) | Doble crítico (*twin Q-networks*) para reducir la sobreestimación, política Tanh-Gaussiana y ajuste automático de la entropía |
| **TD3** (Twin Delayed DDPG) | Actor determinista, doble crítico, *target policy smoothing* y actualizaciones retrasadas. *Curriculum learning* (primero equilibrio, luego caminata) y *reward shaping* según el avance, el contacto de los pies con el suelo y la estabilidad del torso |

Para evaluar la robustez, PPO incluye un **ambiente modificado** con cuatro niveles de dificultad (`easy`, `medium`, `hard` y `extreme`) que combinan viento lateral, baja fricción y pendientes. SAC se evaluó aplicando una fuerza de viento sobre el torso.

## Resultados del reentrenamiento (diciembre de 2026)

Después del curso corregimos los tres algoritmos y los volvimos a entrenar en igualdad de condiciones: `Humanoid-v5` con su recompensa original, piso plano, sin perturbaciones y 5 millones de pasos cada uno. De cada algoritmo elegimos el checkpoint con el peor episodio más alto (10 episodios) y lo evaluamos con 40 episodios nuevos, sin ruido y con las mismas semillas para los tres.

### Comparación base

| Agente | Retorno medio | Peor episodio | Caídas | Velocidad |
|---|---|---|---|---|
| **SAC** (5M) | **9.363** | **9.311** | 0 de 40 | **3,80 m/s** |
| **PPO** (5M) | 7.545 | 7.487 | 0 de 40 | 2,33 m/s |
| **TD3** (4,8M) | 7.416 | 478 | 1 de 40 | 2,35 m/s |

- **SAC** obtiene el mayor retorno y es el más rápido, pero varía mucho entre checkpoints: de los 20 guardados entre 3,1M y 5M, solo 10 completan todos los episodios sin caerse.
- **PPO** es el más parejo durante el entrenamiento: no se cae desde 1,5M pasos y mejora en cada checkpoint evaluado.
- **PPO y TD3** quedan casi empatados. La diferencia en la media se debe a la única caída de TD3.

### Robustez

Los mismos agentes, sin reentrenar, frente a perturbaciones que no vieron al entrenar. Caídas en 40 episodios (menos es mejor):

| Condición | SAC | PPO | TD3 |
|---|---|---|---|
| Viento en contra, 10 N | **0** | 40 | 40 |
| Viento hacia la izquierda, 10 N | **37** | 40 | 40 |
| Viento hacia la derecha, 10 N | 34 | **0** | 40 |
| Fricción 0,6 (normal: 1,0) | **0** | 12 | 6 |
| Fricción 0,4 | 23 | **6** | 18 |
| Fricción 0,2 | 40 | 40 | 40 |
| Subida de 3° | **0** | 23 | 5 |
| Bajada de 3° | **0** | 40 | 40 |
| Pendiente lateral de 3°, baja a la izquierda | **7** | 18 | 39 |
| Pendiente lateral de 3°, baja a la derecha | **0** | **0** | 39 |

En las 20 condiciones de viento, fricción y pendiente que probamos, SAC se cayó en el 48% de los episodios, PPO en el 62% y TD3 en el 88%.

- **SAC es el más robusto en general**, además del más rápido.
- **PPO depende del lado:** resiste bien los empujes hacia la derecha y mal los empujes hacia la izquierda.
- **El viento también altera lo que observa la red.** `Humanoid-v5` incluye en la observación la fuerza externa sobre el torso, casi siempre nula durante el entrenamiento. Al ocultar ese dato, las caídas por viento bajan de 189 a 73 de 360 en SAC, de 238 a 162 en PPO y de 360 a 213 en TD3.

### Escalones

El *escalón* sube el piso y lo deja arriba; el *tope* es una barra de 20 cm de ancho. Los agentes no observan el terreno. Caídas en 40 episodios y, entre paréntesis, en cuántos superan el obstáculo:

| Obstáculo | SAC | PPO | TD3 |
|---|---|---|---|
| Escalón de 2 cm | 0 (40) | 0 (40) | 31 (37) |
| Tope de 2 cm | 0 (40) | 0 (40) | 11 (34) |
| Escalón de 5 cm | 36 (40) | **0** (40) | 40 (3) |
| Tope de 5 cm | 9 (39) | **6** (34) | 39 (1) |
| Escalón de 10 cm | 40 (21) | **37** (3) | 40 (0) |
| Tope de 10 cm | **23** (20) | 40 (0) | 40 (0) |

- **TD3 casi no levanta los pies:** la altura máxima mediana por paso (pie derecho / izquierdo) es de 4 / 6 cm, contra 11 / 21 cm de PPO y 19 / 31 cm de SAC. Es coherente con que falle desde obstáculos de 2 a 5 cm.
- **SAC sube siempre el escalón de 5 cm, pero suele caerse después**, porque observa una altura distinta a la del entrenamiento. Al corregir ese valor, sus caídas bajan de 36 a 6.

### Conclusión

En estas pruebas SAC es el mejor en rendimiento, velocidad y robustez general. PPO es el más estable al entrenar y el que mejor resiste el escalón de 5 cm. TD3 iguala a PPO en piso plano, pero es el más frágil fuera de él. **Un buen retorno en el ambiente original no garantiza robustez:** PPO y TD3 tienen retornos casi iguales y resisten las perturbaciones de forma muy distinta.

**Limitaciones:** hay un solo entrenamiento por algoritmo, así que las diferencias pequeñas (como PPO y TD3 en piso plano) no son concluyentes. El entrenamiento de SAC se retomó en 2,5M pasos sin su *replay buffer*. TD3 usa retornos de 3 pasos y LayerNorm en los críticos, no la versión original.

Las pruebas de robustez y escalones se repiten con `evaluar_robustez.py`.

## Resultados de la presentación (2025)

Conclusiones del trabajo original del curso, con otros entrenamientos. No son comparables con las de arriba.

> **Corrección:** el piso resbaladizo del ambiente modificado de PPO no tenía efecto por un error en el código, ya corregido. Las pruebas de robustez de PPO de esta etapa, incluido el video, tuvieron viento pero no baja fricción.

- **SAC** aprende rápido: a los 400 mil pasos ya mantiene el equilibrio y a los 1,6 millones camina de forma coordinada. Pero es inestable: cerca de los 900 mil pasos su recompensa cayó de ~4.000 a ~2.000, y el viento logra derribarlo.
- **PPO** resultó el más robusto para la locomoción. El *early stopping* por KL evita actualizaciones demasiado bruscas y el learning rate decreciente permite un control fino al final del entrenamiento.
- **TD3** necesitó un entrenamiento progresivo (equilibrio → caminata) para no quedar atrapado en malas soluciones.

**Conclusión:** no hay un algoritmo óptimo para todo. En control continuo es clave entrenar de forma progresiva y **observar el comportamiento del agente**, no solo la recompensa, para detectar soluciones no deseadas.

### Videos

| Video | Contenido |
|---|---|
| [`HumanoidSinEntrenar.mp4`](Videos/HumanoidSinEntrenar.mp4) | El humanoide antes de entrenar |
| [`SAC_Balance.mp4`](Videos/SAC_Balance.mp4) | SAC manteniendo el equilibrio |
| [`SAC_Caminar.mp4`](Videos/SAC_Caminar.mp4) | SAC caminando |
| [`SAC_Robustez.mp4`](Videos/SAC_Robustez.mp4) | SAC bajo viento |
| [`PPO_Robustez.mp4`](Videos/PPO_Robustez.mp4) | PPO en el ambiente modificado |

La presentación completa, con las curvas de entrenamiento, está en [`AgenteHumanoideEnMujocoFinal_.pdf`](AgenteHumanoideEnMujocoFinal_.pdf).

## Estructura

```
├── PPO/
│   ├── ppo_funcional_vectorized.py   entrenamiento y evaluación de PPO (ambiente normal, modificado y terreno variable)
│   └── test_terreno.py               comprueba el terreno variable
├── SAC/
│   ├── sac.py                        entrenamiento de SAC
│   ├── eval_sac.py                   evaluación de todos los checkpoints
│   ├── visualize_sac.py              visualización del último modelo
│   └── viento.py                     evaluación con viento sobre el torso
├── TD3/
│   ├── td3_train.py                  entrenamiento de TD3 (etapas balance y walk)
│   └── td3_watch.py                  visualización de un checkpoint
├── evaluar_robustez.py               compara los tres agentes con viento, piso resbaladizo, pendiente y escalones
├── Videos/                           ejecuciones de los agentes
├── requirements.txt                  dependencias
├── kaggle_entrenamiento.ipynb        notebook para entrenar en Kaggle (clona el repo, entrena y reanuda)
└── AgenteHumanoideEnMujocoFinal_.pdf presentación final
```

## Cómo correrlo

```bash
pip install -r requirements.txt
```

Cada script se ejecuta desde su carpeta: `td3_watch.py` importa `td3_train.py`, `eval_sac.py`, `visualize_sac.py` y `viento.py` importan `sac.py`, y los modelos se guardan con rutas relativas.

**PPO**
```bash
cd PPO
python ppo_funcional_vectorized.py --mode train                                  # entrenar desde cero (ambiente modificado, 10M pasos)
python ppo_funcional_vectorized.py --mode train --env normal --total_steps 5000000  # entrenar en el ambiente normal, 5M pasos
python ppo_funcional_vectorized.py --mode resume                                 # continuar desde un checkpoint (mismos --env y --total_steps)
python ppo_funcional_vectorized.py --mode resume --env terrain --total_steps 10000000 \
  --checkpoint checkpoints/checkpoint_5001216.pt                                 # adaptar un modelo que ya camina a terreno variable
# --env terrain_hard agrega escaleras y piso más resbaladizo; --env terrain_vision, además, le da la altura del suelo por delante
# --env terrain_skills entrena una dificultad a la vez y después todas juntas
python test_terreno.py                                                           # comprobar el terreno variable
python ppo_funcional_vectorized.py --mode eval                                   # evaluar
python ppo_funcional_vectorized.py --mode eval_modified --difficulty medium      # evaluar en el ambiente modificado
```

**Robustez** (los tres agentes, desde la raíz; las rutas de los modelos están en `CHECKPOINTS`)
```bash
python evaluar_robustez.py                    # 40 episodios por condición, ~10 min con 6 procesos
python evaluar_robustez.py --only friccion    # solo algunas condiciones
python evaluar_robustez.py --checkpoint "PPO terreno=PPO/checkpoints/checkpoint_final.pt"   # otro modelo
```

**SAC**
```bash
cd SAC
python sac.py              # entrenar
python eval_sac.py         # evaluar todos los checkpoints (10 episodios sin ruido) y elegir el mejor
python visualize_sac.py    # ver el último modelo entrenado
python viento.py           # evaluar con viento sobre el torso
# terreno por partes: CONFIG["terrain"] = True y un total_steps mayor; continúa el último checkpoint de models_sac_propio/
python test_sac_terreno.py # comprobar que un SAC de piso plano se puede continuar en terreno
```

**TD3**
```bash
cd TD3
python td3_train.py --run_name TD3_base --stage env --total_steps 3000000   # línea base: recompensa original del ambiente
# por defecto usa retornos de 3 pasos y LayerNorm en los críticos; TD3 original: --n_step 1 --no_layernorm
python td3_train.py --run_name TD3_partes --terrain --total_steps 8000000 \
  --resume runs_td3/TD3_base/td3_best.pt                             # terreno por partes, desde un modelo que ya camina
python td3_train.py --run_name TD3_stage1_balance --stage balance    # etapa 1: equilibrio
python td3_train.py --run_name TD3_stage2_walk --stage walk          # etapa 2: caminata
python td3_train.py --run_name TD3_stage2_walk --stage walk \
  --resume runs_td3/TD3_stage2_walk/checkpoints/td3_step_5000000.pt --total_steps 20000000
python td3_watch.py --run_dir runs_td3/TD3_stage2_walk --target_steps 18000000 --episodes 3
python td3_watch.py --run_dir runs_td3/TD3_base --best   # td3_best.pt: el modelo con la mejor evaluación
```

## Referencias

- [ProfessorNova/PPO-Humanoid](https://github.com/ProfessorNova/PPO-Humanoid)
- [xbpeng/DeepMimic](https://github.com/xbpeng/DeepMimic)
- [DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3)
