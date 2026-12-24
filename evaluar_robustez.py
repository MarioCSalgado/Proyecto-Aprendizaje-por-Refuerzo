"""Compara PPO, SAC y TD3 ya entrenados bajo viento, piso resbaladizo, pendiente y escalones (sin ruido ni ventana).
Todos usan las mismas semillas. Guarda un episodio por fila en un CSV e imprime el resumen."""
import argparse
import csv
import os
import pickle
import sys
from multiprocessing import Pool

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # las redes son chicas: en CPU es más rápido y permite varios procesos
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("PPO", "SAC", "TD3")]

import gymnasium as gym
import numpy as np
import torch

from ppo_funcional_vectorized import (ActorCritic, HardTerrainWrapper, SlipperyFloorWrapper, SlopedFloorWrapper, TerrainWrapper,
                                      WindForceWrapper, make_humanoid_with_boxes, measure_fall_from_ground, terrain_scan)

CHECKPOINTS = {
    "SAC": "SAC/models_sac_propio/policy_5000000.pth",
    "PPO": "PPO/checkpoints/checkpoint_5001216.pt",
    "TD3": "TD3/runs_td3/TD3_base/td3_best.pt",
}


class HideWind(gym.ObservationWrapper):
    """Humanoid-v5 observa la fuerza externa de cada cuerpo (cfrc_ext), así que el viento también altera la
    entrada de la red. Esto borra las 6 entradas del torso para medir solo el empujón físico."""
    def observation(self, obs):
        obs[270:276] = 0.0
        return obs


class Obstacle(gym.Wrapper):
    """Obstáculo de `height` m de alto y `depth` m de largo que cruza todo el camino. El agente no lo observa.
    Con steps > 1 es una escalera que sube y baja, con peldaños de `height` y huella de `TREAD`.
    Parte a 8-10 m según la semilla, para no llegar siempre en la misma fase del paso."""
    X = 8.0
    TREAD = 0.5

    def __init__(self, height, depth, steps=1):
        super().__init__(make_humanoid_with_boxes(
            [(self.X + k * self.TREAD, depth + 2 * self.TREAD * (steps - 1 - k), 0, (k + 1) * height)
             for k in range(steps)]))
        # 2 m más allá del borde (o del final de la escalera): no basta con caer encima
        self.goal = self.X + 2 + (depth + 2 * self.TREAD * (steps - 1) if steps > 1 else 0)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        u = self.env.unwrapped
        qpos = u.data.qpos.copy()
        qpos[0] -= np.random.default_rng(seed).uniform(0, 2)  # x no está en la observación
        u.set_state(qpos, u.data.qvel.copy())
        return obs, info

    def step(self, action):
        obs, reward, fell, truncated, info = self.env.step(action)
        info["crossed"] = info["x_position"] > self.goal
        return obs, reward, fell, truncated, info


class SingleTerrain(TerrainWrapper):
    """Terreno de intensidad fija, para probar una dificultad a la vez o varias juntas: `friction`, `wind` (N, cambia de dirección
    cada ~6 s) u obstáculos seguidos de `obstacle` m (topes de 20 cm y plataformas de 6 m, cada 2-4 m)."""
    def __init__(self, friction=1.0, wind=0.0, obstacle=0.0, **kwargs):
        super().__init__(level=0.0, adaptive=False, **kwargs)
        self.friction, self.force, self.obstacle = friction, wind, obstacle

    def _new_wind(self):
        angle = self.env.unwrapped.np_random.uniform(0, 2 * np.pi)
        self.wind = [self.force * np.cos(angle), self.force * np.sin(angle), 0.0]

    def _place_next_box(self):
        i = self.next_box
        super()._place_next_box()
        if self.obstacle > 0:
            self.env.unwrapped.model.geom_pos[1 + i, 2] = self.obstacle - (self.THICKNESS + 0.01) / 2

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.env.unwrapped.model.geom_friction[self.ground, 0] = self.friction
        self.max_wind, self.max_height = self.force, self.obstacle
        return obs, info

    def step(self, action):
        measure_fall_from_ground(self.env.unwrapped)
        return super().step(action)


# "izquierda"/"derecha" = hacia dónde empuja el viento o baja la pendiente; se prueban ambas porque la marcha es asimétrica
# Fuerza en N sobre el torso (el humanoide pesa ~42 kg); fricción normal = 1.0; pendiente en grados
CONDITIONS = {"normal": lambda e: e}
CONDITIONS["normal (oculto)"] = HideWind  # control: borrar esas entradas no debe cambiar nada sin viento
for f in (5, 10, 25):
    for label, angle in (("izquierda", 90), ("derecha", 270), ("en contra", 180)):
        CONDITIONS[f"viento {label} {f}N"] = lambda e, f=f, a=angle: WindForceWrapper(e, f, a)
        CONDITIONS[f"viento {label} {f}N (oculto)"] = lambda e, f=f, a=angle: HideWind(WindForceWrapper(e, f, a))
for mu in (0.6, 0.4, 0.2):
    CONDITIONS[f"friccion {mu}"] = lambda e, mu=mu: SlipperyFloorWrapper(e, mu)
for a in (3, 6):
    CONDITIONS[f"subida {a}"] = lambda e, a=a: SlopedFloorWrapper(e, a, "y")
    CONDITIONS[f"bajada {a}"] = lambda e, a=a: SlopedFloorWrapper(e, -a, "y")
    CONDITIONS[f"lateral izquierda {a}"] = lambda e, a=a: SlopedFloorWrapper(e, -a, "x")
    CONDITIONS[f"lateral derecha {a}"] = lambda e, a=a: SlopedFloorWrapper(e, a, "x")
for cm in (0.1, 2, 5, 10):  # 0.1 cm: control, no debe cambiar nada
    CONDITIONS[f"escalon {cm}cm"] = lambda e, h=cm / 100: Obstacle(h, 200)
    CONDITIONS[f"tope {cm}cm"] = lambda e, h=cm / 100: Obstacle(h, 0.2)
for cm in (5, 10):
    CONDITIONS[f"escalera {cm}cm"] = lambda e, h=cm / 100: Obstacle(h, 2.0, steps=4)
for mu in (0.5, 0.4, 0.35, 0.3, 0.25, 0.2):  # una dificultad a la vez, cada vez más fuerte
    CONDITIONS[f"solo piso {mu}"] = lambda e, mu=mu, **k: SingleTerrain(friction=mu, **k)
for f in (10, 15, 20, 25, 30, 40):
    CONDITIONS[f"solo viento {f}N"] = lambda e, f=f, **k: SingleTerrain(wind=f, **k)
for cm in (5, 8, 10, 12, 15, 20):
    CONDITIONS[f"solo obstaculos {cm}cm"] = lambda e, h=cm / 100, **k: SingleTerrain(obstacle=h, **k)
for name, mu, f, cm in (("suave", 0.5, 10, 5), ("media", 0.4, 15, 8), ("fuerte", 0.3, 20, 10)):  # las tres a la vez
    CONDITIONS[f"juntas {name}"] = lambda e, mu=mu, f=f, h=cm / 100, **k: SingleTerrain(mu, f, h, **k)
for level in (0.5, 1.0):  # todo mezclado y al azar, como en --env terrain (mixto) y terrain_hard (dificil, 30 s)
    CONDITIONS[f"dificil {level}"] = lambda e, n=level: HardTerrainWrapper(level=n, adaptive=False)
    CONDITIONS[f"mixto {level}"] = lambda e, n=level: TerrainWrapper(level=n, adaptive=False)


def load_policy(name, path, env):
    """Devuelve una función obs -> acción determinista. El algoritmo es el comienzo del nombre (PPO, SAC o TD3)."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    O, A = env.observation_space.shape[0], env.action_space
    if name.startswith("PPO"):
        n_inputs = data["model_state"]["actor.0.weight"].shape[1]
        net = ActorCritic(n_inputs, A.shape[0], data["config"]["hidden"], action_low=A.low, action_high=A.high)
        net.load_state_dict(data["model_state"])
        rms = data["obs_rms"]
        see = (lambda o: np.append(o, terrain_scan(env))) if n_inputs > O else (lambda o: o)  # entrenado con visión
        norm = lambda o: np.clip((see(o) - rms["mean"]) / np.sqrt(rms["var"] + 1e-8), -10, 10)
        act = lambda x: torch.tanh(net.actor(x)) * net.action_scale + net.action_bias
    elif name.startswith("SAC"):
        from sac import GaussianPolicy
        with open(path.replace("policy_", "vec_normalize_").replace(".pth", ".pkl"), "rb") as f:
            vec = pickle.load(f)
        n_inputs = len(vec.obs_rms.mean)
        net = GaussianPolicy(n_inputs, A.shape[0], A)
        net.load_state_dict(data)
        norm = vec.normalize_obs
        if n_inputs > O:  # entrenado con visión
            norm = lambda o: vec.normalize_obs(np.append(o, terrain_scan(env)))
        act = lambda x: net.sample(x)[2]
    else:
        from td3_train import Actor, RunningNorm
        n_inputs = len(data["obs_norm"]["mean"])
        act = Actor(n_inputs, A.shape[0], float(A.high[0]), data["cfg"]["hidden"])
        act.load_state_dict(data["actor"])
        rms = RunningNorm(n_inputs)
        rms.load_state_dict(data["obs_norm"])
        norm = (lambda o: rms(np.append(o, terrain_scan(env)))) if n_inputs > O else rms  # entrenado con visión

    @torch.no_grad()
    def policy(obs):
        return act(torch.as_tensor(np.asarray(norm(obs)), dtype=torch.float32)[None]).numpy()[0]
    return policy


def run(task):
    name, path, cond, seeds = task
    torch.set_num_threads(1)
    env = CONDITIONS[cond](gym.make("Humanoid-v5"))
    policy = load_policy(name, path, env)
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        ret, steps, vel, done = 0.0, 0, 0.0, False
        while not done:
            obs, reward, fell, truncated, info = env.step(policy(obs))
            ret, steps, vel, done = ret + reward, steps + 1, vel + info["x_velocity"], fell or truncated
        rows.append([name, cond, seed, ret, steps, vel / steps, vel * env.unwrapped.dt, int(fell),
                     float(info.get("crossed", "nan"))])
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--only", default="", help="solo las condiciones que contienen este texto")
    ap.add_argument("--first_seed", type=int, default=1000)
    ap.add_argument("--checkpoint", action="append", metavar="NOMBRE=RUTA",
                    help="evalúa este modelo en vez de los de CHECKPOINTS (se puede repetir); "
                         "NOMBRE empieza con PPO, SAC o TD3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="robustez.csv")
    args = ap.parse_args()
    if args.episodes < 1:
        ap.error("--episodes debe ser al menos 1")
    conditions = [c for c in CONDITIONS if args.only in c]
    if not conditions:
        ap.error(f"ninguna condición contiene '{args.only}'")
    agents = {n: os.path.join(ROOT, p) for n, p in CHECKPOINTS.items()}
    if args.checkpoint:
        agents = dict(c.partition("=")[::2] for c in args.checkpoint)
    for n, p in agents.items():
        if not n.startswith(("PPO", "SAC", "TD3")) or not os.path.isfile(p):
            ap.error(f"checkpoint no válido: '{n}={p}'")

    seeds = range(args.first_seed, args.first_seed + args.episodes)
    tasks = [(n, p, c, seeds[i:i + 10]) for c in conditions for n, p in agents.items() for i in range(0, args.episodes, 10)]
    with Pool(args.workers) as pool:
        rows = [r for chunk in pool.map(run, tasks, chunksize=1) for r in chunk]

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agente", "condicion", "semilla", "retorno", "pasos", "velocidad", "distancia", "caida", "supera_obstaculo"])
        w.writerows(rows)

    print(f"{'condicion':32}{'agente':14}{'media':>8}{'peor':>8}{'caidas':>9}{'m/s':>7}{'dist m':>8}{'supera':>8}")
    for c in conditions:
        for n in agents:
            x = np.array([r[3:] for r in rows if r[:2] == [n, c]])
            print(f"{c:32}{n:14}{x[:, 0].mean():8.0f}{x[:, 0].min():8.0f}{int(x[:, 4].sum()):5d}/{len(x):<3d}{x[:, 2].mean():7.2f}{x[:, 3].mean():8.1f}{x[:, 5].mean():8.0%}")


if __name__ == "__main__":
    main()
