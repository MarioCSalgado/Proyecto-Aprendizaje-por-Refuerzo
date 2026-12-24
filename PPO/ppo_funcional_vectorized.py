import math
import os
import tempfile
import time
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
from gymnasium import Wrapper
from gymnasium.envs import mujoco as gym_mujoco
from gymnasium.wrappers.utils import RunningMeanStd
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter
from dataclasses import asdict 

#Utils
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, gain=std)
    nn.init.constant_(layer.bias, bias_const)
    return layer

#WRAPPERS PARA AMBIENTES MODIFICADOS
class WindForceWrapper(Wrapper):
    def __init__(self, env, wind_strength=2.0, wind_direction=90, 
                 variable_wind=False, change_frequency=500):
        super().__init__(env)
        self.wind_strength = wind_strength
        self.base_direction = wind_direction
        self.variable_wind = variable_wind
        self.change_frequency = change_frequency
        self.step_count = 0
        self.current_wind = self._compute_wind_force(wind_direction)
        
    def _compute_wind_force(self, angle_deg):
        """Convierte ángulo a vector de fuerza en el plano XY"""
        angle_rad = np.deg2rad(angle_deg)
        force_x = self.wind_strength * np.cos(angle_rad)
        force_y = self.wind_strength * np.sin(angle_rad)
        return np.array([force_x, force_y, 0.0])  # Z=0 (horizontal)
    
    def reset(self, **kwargs):
        self.step_count = 0
        self.current_wind = self._compute_wind_force(self.base_direction)
        return self.env.reset(**kwargs)
    
    def step(self, action):
        #Actualizar dirección del viento si es variable
        if self.variable_wind and self.step_count % self.change_frequency == 0:
            #Viento aleatorio ±45° de la dirección base
            angle = self.base_direction + np.random.uniform(-45, 45)
            self.current_wind = self._compute_wind_force(angle)
        
        #Aplicar fuerza antes del step
        if hasattr(self.env.unwrapped, 'data'):
            #Aplicar fuerza al torso (body 1 en Humanoid-v5)
            torso_id = 1
            self.env.unwrapped.data.xfrc_applied[torso_id, :3] = self.current_wind
        
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_count += 1
        
        return obs, reward, terminated, truncated, info


class SlipperyFloorWrapper(Wrapper):
    def __init__(self, env, friction_coef=0.3):
        super().__init__(env)
        self.friction_coef = max(0.01, min(1.0, friction_coef))
        self.original_friction = None
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        #Modificar fricción del suelo (geom 0 = floor)
        if hasattr(self.env.unwrapped, 'model'):
            model = self.env.unwrapped.model
            #Guardar fricción original la primera vez
            if self.original_friction is None:
                self.original_friction = model.geom_friction[0].copy()
            
            #Aplicar nueva fricción
            #geom_friction tiene 3 componentes: [sliding, torsional, rolling]
            model.geom_friction[0] = [
                self.friction_coef,     
                self.friction_coef * 0.5, 
                self.friction_coef * 0.1 
            ]
            #Sin prioridad MuJoCo usa la fricción mayor del par pie-suelo (1.0) y el cambio no tiene efecto
            model.geom_priority[0] = 1
        
        return obs, info
    
    def close(self):
        # Restaurar fricción original al cerrar
        if self.original_friction is not None and hasattr(self.env.unwrapped, 'model'):
            self.env.unwrapped.model.geom_friction[0] = self.original_friction
            self.env.unwrapped.model.geom_priority[0] = 0
        super().close()


class SlopedFloorWrapper(Wrapper):
    """Simula la pendiente inclinando la gravedad (equivale a inclinar el piso; el humanoide avanza en +X).
    Eje 'y': frontal, ángulo positivo = subida, negativo = bajada. Eje 'x': lateral."""
    def __init__(self, env, slope_angle=10.0, slope_axis='y'):
        super().__init__(env)
        angle_rad = np.deg2rad(slope_angle)
        gravity = self.env.unwrapped.model.opt.gravity
        gravity[0 if slope_axis.lower() == 'y' else 1] = -9.81 * np.sin(angle_rad)
        gravity[2] = -9.81 * np.cos(angle_rad)

    def close(self):
        self.env.unwrapped.model.opt.gravity[:] = [0, 0, -9.81]
        super().close()


def make_challenging_humanoid(difficulty='medium', wind=True, slippery=True, slope=False, **kwargs):
    # Configuraciones predefinidas
    configs = {
        'easy': {
            'wind_strength': 3.0,
            'friction_coef': 0.6,     
            'slope_angle': 0.0,        
            'wind_direction': 270,    
        },
        'medium': {
            'wind_strength': 10.0,
            'friction_coef': 0.6,    
            'slope_angle': 0.0,      
            'wind_direction': 270,    
        },
        'hard': {
            'wind_strength': 4.0,
            'friction_coef': 0.1,   
            'slope_angle': 15.0,     
            'wind_direction': 270,  
        },
        'extreme': {
            'wind_strength': 6.0,
            'friction_coef': 0.05,
            'slope_angle': 20.0,
            'wind_direction': 270,    
            'variable_wind': True,
        }
    }
    
    config = configs.get(difficulty, configs['medium'])
    
    #Crear ambiente base
    env = gym.make('Humanoid-v5', **kwargs)
    
    if slippery:
        env = SlipperyFloorWrapper(env, friction_coef=config['friction_coef'])
        print(f"Suelo resbaladizo")
    
    if slope:
        env = SlopedFloorWrapper(env, slope_angle=config['slope_angle'], slope_axis='y')
        print(f"Pendiente")
    
    if wind:
        env = WindForceWrapper(
            env,
            wind_strength=config['wind_strength'],
            wind_direction=config['wind_direction'],
            variable_wind=config.get('variable_wind', False)
        )
        wind_type = "variable" if config.get('variable_wind') else "constante"
        direction_str = {
            0: "a favor",
            90: "lateral izquierdo",
            180: "en contra",
            270: "lateral derecho"
        }.get(config['wind_direction'], f"{config['wind_direction']}°")
        
        print(f" Viento {wind_type}: {config['wind_strength']:.1f}N {direction_str}")
    
    return env


def make_humanoid_with_boxes(boxes, **kwargs):
    """Humanoid-v5 con cajas fijas que cruzan todo el camino. Cada caja: (x inicial, largo, z inferior, z superior), en m.
    Las cajas son geoms 1..n del modelo y no cambian la observación."""
    xml = os.path.join(os.path.dirname(gym_mujoco.__file__), "assets", "humanoid.xml")
    with open(xml, encoding="utf-8") as f:
        text = f.read()
    geoms = "".join(
        f'<geom name="box{i}" type="box" condim="3" friction="1 .1 .1" '
        f'pos="{x + length / 2} 0 {(low + top) / 2}" size="{length / 2} 100 {(top - low) / 2}"/>'
        for i, (x, length, low, top) in enumerate(boxes))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "humanoid.xml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace("</worldbody>", geoms + "</worldbody>"))
        return gym.make("Humanoid-v5", xml_file=path, **kwargs)


def ground_height(model, x):
    """Altura del suelo (piso o caja) en cada posición x."""
    boxes = np.flatnonzero(model.geom_bodyid == 0)[1:]  # el geom 0 es el piso
    pos, size = model.geom_pos[boxes], model.geom_size[boxes]
    inside = np.abs(np.reshape(x, (-1, 1)) - pos[:, 0]) <= size[:, 0]
    return np.max(np.where(inside, pos[:, 2] + size[:, 2], 0.0), axis=1, initial=0.0)


def measure_fall_from_ground(u):
    """Humanoid-v5 da por caído al torso fuera de 1-2 m sobre z=0; arriba de un obstáculo hay que medir desde el suelo.
    Se usa el punto más bajo a su alrededor para no confundir un peldaño que recién empieza con una caída."""
    ground = ground_height(u.model, u.data.qpos[0] + np.array([-0.5, 0.0, 0.5])).min()
    u._healthy_z_range = (1.0 + ground, 2.0 + ground)


SCAN = np.linspace(-0.3, 1.5, 19)  # m por delante del torso, cada 10 cm


def terrain_scan(env):
    """Lo que "ve" el agente: altura del suelo en SCAN, en decímetros para que quede en la escala de las demás entradas."""
    return 10.0 * ground_height(env.unwrapped.model, env.unwrapped.data.qpos[0] + SCAN)


class TerrainScanWrapper(gym.ObservationWrapper):
    """Agrega terrain_scan al final de la observación."""
    def __init__(self, env):
        super().__init__(env)
        n = env.observation_space.shape[0] + len(SCAN)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float64)

    def observation(self, obs):
        return np.concatenate([obs, terrain_scan(self)])


class TerrainWrapper(Wrapper):
    """Terreno distinto en cada episodio: viento, piso resbaladizo, pendiente en cualquier dirección y obstáculos
    (topes de 20 cm y plataformas de 6 m, que obligan a subir y a bajar). Cada dificultad aparece la mitad de las veces.
    `level` (0 a 1) escala los máximos. Con adaptive=True sube si el agente completa el episodio y baja si se cae,
    y 1 de cada 5 episodios es en el ambiente normal para que no olvide caminar en plano."""
    MAX_WIND = 20.0      # N
    MIN_FRICTION = 0.35
    MAX_SLOPE = 6.0      # grados
    MAX_HEIGHT = 0.08    # m
    LOWEST = 0.3         # la caja más baja de un episodio, como fracción de la más alta
    LENGTHS = (0.2, 6.0, 0.2, 6.0)
    THICKNESS = 1.0      # las cajas suben o bajan enteras: cambiarles el tamaño exigiría recalcular geom_rbound

    def __init__(self, level=0.0, adaptive=True, **kwargs):
        super().__init__(make_humanoid_with_boxes([(5.0, n, -self.THICKNESS, 0.01) for n in self.LENGTHS], **kwargs))
        self.level, self.adaptive = level, adaptive
        model = self.env.unwrapped.model
        # la fase media de colisión usa cajas envolventes precalculadas, que no siguen a los geoms movidos
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        self.ground = list(range(len(self.LENGTHS) + 1))  # piso y cajas
        model.geom_priority[self.ground] = 1  # manda la fricción del suelo, no la del pie

    def _place_next_box(self):
        """Pone la caja más antigua delante de la última, con altura nueva."""
        rng, model = self.env.unwrapped.np_random, self.env.unwrapped.model
        i, length = self.next_box, self.LENGTHS[self.next_box]
        x = self.last_end + rng.uniform(2, 4)
        top = self.max_height * rng.uniform(self.LOWEST, 1) if self.max_height > 0 else -0.05  # sin obstáculos: bajo el piso
        model.geom_pos[1 + i] = [x + length / 2, 0, top - (self.THICKNESS + 0.01) / 2]
        self.box_end[i] = self.last_end = x + length
        self.next_box = (i + 1) % len(self.LENGTHS)

    def _new_wind(self):
        rng = self.env.unwrapped.np_random
        angle, force = rng.uniform(0, 2 * np.pi), self.max_wind * rng.uniform(0.3, 1)
        self.wind = [force * np.cos(angle), force * np.sin(angle), 0.0]

    def _new_episode(self):
        self.flat = self.adaptive and self.env.unwrapped.np_random.random() < 0.2

    def _severity(self, kind):
        """Intensidad (0 a 1) de una dificultad en este episodio."""
        rng = self.env.unwrapped.np_random
        level = 0.0 if self.flat else self.level
        return level * rng.random() if rng.random() < 0.5 else 0.0

    def _update_level(self, fell):
        if not self.flat:
            self.level = float(np.clip(self.level + (-0.05 if fell else 0.05), 0, 1))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        rng, model = self.env.unwrapped.np_random, self.env.unwrapped.model
        self._new_episode()

        model.geom_friction[self.ground, 0] = 1.0 - self._severity("piso") * (1.0 - self.MIN_FRICTION)
        slope, direction = np.deg2rad(self._severity("pendiente") * self.MAX_SLOPE), rng.uniform(0, 2 * np.pi)
        model.opt.gravity[:] = -9.81 * np.array(
            [np.sin(slope) * np.cos(direction), np.sin(slope) * np.sin(direction), np.cos(slope)])
        self.max_wind = self._severity("viento") * self.MAX_WIND
        self._new_wind()
        self.max_height = self._severity("obstaculos") * self.MAX_HEIGHT
        self.next_box, self.last_end, self.box_end = 0, 1.0, [-np.inf] * len(self.LENGTHS)
        for _ in self.LENGTHS:
            self._place_next_box()
        return obs, info

    def step(self, action):
        if self.env.unwrapped.np_random.random() < 1 / 400:  # el viento cambia cada ~6 s
            self._new_wind()
        self.env.unwrapped.data.xfrc_applied[1, :3] = self.wind  # body 1 = torso
        obs, reward, terminated, truncated, info = self.env.step(action)
        if info["x_position"] > self.box_end[self.next_box] + 2:  # ya quedó atrás
            self._place_next_box()
        if self.adaptive and (terminated or truncated):
            self._update_level(terminated)
        return obs, reward, terminated, truncated, info


class HardTerrainWrapper(TerrainWrapper):
    """Segunda ronda: piso más resbaladizo, obstáculos más altos, escaleras de 2 a 4 peldaños que suben y bajan,
    y episodios de 30 s."""
    MIN_FRICTION = 0.2
    MAX_HEIGHT = 0.12
    LENGTHS = (6.0,) * 8  # reserva de cajas: el largo se cambia al colocarlas

    def __init__(self, level=0.0, adaptive=True, **kwargs):
        super().__init__(level, adaptive, max_episode_steps=2000, **kwargs)
        # radio envolvente fijo y mayor que el de cualquier caja (miden 200 m de ancho): permite cambiarles el largo
        self.env.unwrapped.model.geom_rbound[self.ground[1:]] = 101.0

    def _place_next_box(self):
        """Pone delante el próximo obstáculo si ya quedaron atrás las cajas que necesita.
        Una escalera son cajas superpuestas, cada una más corta y más alta que la anterior."""
        u = self.env.unwrapped
        rng, model = u.np_random, u.model
        if self.pending is None:
            kind = rng.integers(3)
            if self.max_height == 0 or kind == 0:
                self.pending = 1, 0.0, 0.2    # tope: (peldaños, huella, largo de arriba)
            elif kind == 1:
                self.pending = 1, 0.0, 6.0    # plataforma
            else:
                self.pending = int(rng.integers(2, 5)), rng.uniform(0.35, 0.6), rng.uniform(1, 3)
        steps, tread, top_length = self.pending
        slots = [(self.next_box + k) % len(self.LENGTHS) for k in range(steps)]
        if any(self.box_end[i] + 2 > u.data.qpos[0] for i in slots):
            return
        x = self.last_end + rng.uniform(2, 4)
        riser = self.max_height * rng.uniform(0.3, 1)
        for k, i in enumerate(slots):
            length = top_length + 2 * tread * (steps - 1 - k)
            start = x + k * tread
            top = riser * (k + 1) if riser > 0 else -0.05
            model.geom_size[1 + i, 0] = model.geom_aabb[1 + i, 3] = length / 2
            model.geom_pos[1 + i] = [start + length / 2, 0, top - (self.THICKNESS + 0.01) / 2]
            self.box_end[i] = start + length
        self.last_end = self.box_end[slots[0]]
        self.next_box = (slots[-1] + 1) % len(self.LENGTHS)
        self.pending = None

    def reset(self, **kwargs):
        self.pending = None
        return super().reset(**kwargs)

    def step(self, action):
        measure_fall_from_ground(self.env.unwrapped)
        return super().step(action)


class SkillTerrainWrapper(TerrainWrapper):
    """Primero cada dificultad por separado y después todas juntas.
    Cada episodio ejercita una sola habilidad, y cada una tiene su propio nivel. Cuando las cuatro superan MIX_FROM,
    la mitad de los episodios las junta, cada una a la intensidad que ya domina, multiplicada por un quinto nivel."""
    SKILLS = ("piso", "viento", "pendiente", "obstaculos", "juntas")
    MIN_FRICTION = 0.2
    MAX_WIND = 30.0
    MAX_HEIGHT = 0.15
    LOWEST = 0.8
    MIX_FROM = 0.5
    MAX_PAID_SPEED = 2.0  # m/s; con más pasos el agente corría más rápido y se caía más

    def __init__(self, **kwargs):
        super().__init__(level=np.zeros(len(self.SKILLS)), adaptive=True, **kwargs)

    def _new_episode(self):
        rng = self.env.unwrapped.np_random
        together = self.level[:4].min() >= self.MIX_FROM and rng.random() < 0.5
        self.skill = 4 if together else int(rng.integers(4))
        self.flat = rng.random() < 0.1

    def _severity(self, kind):
        k = self.SKILLS.index(kind)
        if self.flat or self.skill not in (k, 4):
            return 0.0
        severity = self.level[k] * self.env.unwrapped.np_random.uniform(0.6, 1)
        return severity * self.level[4] if self.skill == 4 else severity

    def _update_level(self, fell):
        if not self.flat:  # baja el doble de lo que sube: se estabiliza donde completa 2 de cada 3 episodios
            self.level = self.level.copy()
            self.level[self.skill] = np.clip(self.level[self.skill] + (-0.1 if fell else 0.05), 0, 1)

    def step(self, action):
        measure_fall_from_ground(self.env.unwrapped)
        obs, reward, terminated, truncated, info = super().step(action)
        paid = self.env.unwrapped._forward_reward_weight * self.MAX_PAID_SPEED
        return obs, reward - max(0.0, info["reward_forward"] - paid), terminated, truncated, info


TERRAINS = {
    'terrain': TerrainWrapper,
    'terrain_hard': HardTerrainWrapper,
    'terrain_vision': lambda: TerrainScanWrapper(HardTerrainWrapper()),
    'terrain_skills': lambda: TerrainScanWrapper(SkillTerrainWrapper()),
}


#Actor-Critic para acción continua con Tanh-Gaussian
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, log_std_init=-0.5, action_low=None, action_high=None):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01),  # mu
        )
        #std como parámetro independiente por dimensión
        self.log_std = nn.Parameter(torch.ones(act_dim) * log_std_init)

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )

        #Escalas/offset del espacio de accion (para mapear tanh∈[-1,1] a [low,high])
        self.register_buffer("action_low", torch.tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.tensor(action_high, dtype=torch.float32))
        self.register_buffer("action_scale", (self.action_high - self.action_low) / 2.0)
        self.register_buffer("action_bias", (self.action_high + self.action_low) / 2.0)

    def forward(self, obs):
        raise NotImplementedError

    def critic_value(self, obs):
        return self.critic(obs)

    def _normal_dist(self, obs):
        mu = self.actor(obs)
        std = self.log_std.exp().expand_as(mu)
        return Normal(mu, std)

    def sample_action_and_logprob(self, obs):
        dist = self._normal_dist(obs)
        u = dist.rsample()
        a_tanh = torch.tanh(u)
        action = a_tanh * self.action_scale + self.action_bias

        logprob_u = dist.log_prob(u).sum(axis=-1)
        correction = torch.log(1 - a_tanh.pow(2) + 1e-6).sum(axis=-1)
        logprob = logprob_u - correction

        return action, logprob, dist.mean, dist.stddev

    def logprob_of_action(self, obs, action):
        a_tanh = (action - self.action_bias) / (self.action_scale + 1e-8)
        a_tanh = torch.clamp(a_tanh, -0.999999, 0.999999)
        u = 0.5 * (torch.log1p(a_tanh) - torch.log1p(-a_tanh))

        dist = self._normal_dist(obs)
        logprob_u = dist.log_prob(u).sum(axis=-1)
        correction = torch.log(1 - a_tanh.pow(2) + 1e-6).sum(axis=-1)
        logprob = logprob_u - correction
        return logprob

#Rollout Buffer vectorizado con GAE(λ)
class VecRolloutBuffer:
    def __init__(self, T, N, obs_dim, act_dim, device):
        self.T = T
        self.N = N
        self.device = device
        self.obs = torch.zeros((T, N, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((T, N, act_dim), dtype=torch.float32, device=device)
        self.logprobs = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.dones = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.values = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.advantages = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.returns = torch.zeros((T, N), dtype=torch.float32, device=device)
        self.ptr = 0

    def add_batch(self, obs, actions, logprobs, rewards, dones, values):
        t = self.ptr
        if t >= self.T:
            raise IndexError(f"VecRolloutBuffer overflow: t={t} T={self.T}")
        self.obs[t].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.actions[t].copy_(torch.as_tensor(actions, dtype=torch.float32, device=self.device))
        self.logprobs[t].copy_(torch.as_tensor(logprobs, dtype=torch.float32, device=self.device))
        self.rewards[t].copy_(torch.as_tensor(rewards, dtype=torch.float32, device=self.device))
        self.dones[t].copy_(torch.as_tensor(dones, dtype=torch.float32, device=self.device))
        self.values[t].copy_(torch.as_tensor(values, dtype=torch.float32, device=self.device))
        self.ptr += 1

    def compute_gae(self, last_values, gamma=0.995, gae_lambda=0.95):
        adv = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.T)):
            next_value = last_values if t == self.T - 1 else self.values[t + 1]
            next_nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_nonterminal - self.values[t]
            adv = delta + gamma * gae_lambda * next_nonterminal * adv
            self.advantages[t] = adv
        self.returns = self.advantages + self.values

    def get(self, batch_size, shuffle=True):
        T, N = self.T, self.N
        flat_idx = torch.arange(T * N, device=self.device)
        if shuffle:
            flat_idx = flat_idx[torch.randperm(T * N, device=self.device)]
        for start in range(0, T * N, batch_size):
            mb = flat_idx[start:start + batch_size]
            t = (mb // N)
            n = (mb % N)
            yield (
                self.obs[t, n],
                self.actions[t, n],
                self.logprobs[t, n],
                self.advantages[t, n],
                self.returns[t, n],
                self.values[t, n],
            )


class PPOAgent:
    @staticmethod
    def make_env(env_id, seed, idx, reward_scaling, use_modified_env=False, difficulty='medium',
                 terrain=''):
        def thunk():
            if terrain:
                env = TERRAINS[terrain]()
            elif use_modified_env:
                # Ambiente modificado (viento + suelo resbaladizo)
                env = make_challenging_humanoid(
                    difficulty=difficulty,
                    wind=True,
                    slippery=True,
                    slope=False
                )
            else:
                # Ambiente normal
                env = gym.make(env_id)
            
            # Wrapper para escalar la recompensa
            def scale_reward(r):
                return r * reward_scaling
            env = gym.wrappers.TransformReward(env, scale_reward)
            env.action_space.seed(seed + idx)
            env.observation_space.seed(seed + idx)
            return env
        return thunk

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        # Crear ambientes vectorizados.
        # SAME_STEP: el reinicio ocurre en el mismo paso del fin del episodio. Con el modo por defecto
        # de gymnasium 1.x (NEXT_STEP) el paso siguiente es basura (acción ignorada, reward 0, sin done).
        self.envs = gym.vector.AsyncVectorEnv([
            self.make_env(
                cfg.env_id, 
                cfg.seed, 
                i, 
                getattr(cfg, 'reward_scaling', 1.0),
                use_modified_env=getattr(cfg, 'use_modified_env', False),
                difficulty=getattr(cfg, 'difficulty', 'medium'),
                terrain=getattr(cfg, 'terrain', '')
            )
            for i in range(cfg.n_envs)
        ], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
        assert isinstance(self.envs.single_action_space, gym.spaces.Box), "Este ejemplo asume acción continua."
        obs_dim = self.envs.single_observation_space.shape[0]
        act_dim = self.envs.single_action_space.shape[0]

        self.model = ActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden=cfg.hidden,
            action_low=self.envs.single_action_space.low,
            action_high=self.envs.single_action_space.high,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr, eps=1e-5)

        if getattr(cfg, 'use_lr_scheduler', False):
            total_updates = cfg.total_timesteps // (cfg.rollout_steps * cfg.n_envs)
            warmup_updates = getattr(cfg, 'lr_warmup_updates', 10)
            
            def lr_lambda(update):
                if update < warmup_updates:
                    return float(update) / float(max(1, warmup_updates))
                else:
                    progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
                    return 0.5 * (1 + np.cos(np.pi * progress))
            
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
            self.use_scheduler = True
            print(f" LR Scheduler activado (warmup: {warmup_updates} updates)")
        else:
            self.scheduler = None
            self.use_scheduler = False

        self.buffer = VecRolloutBuffer(
            T=cfg.rollout_steps,
            N=cfg.n_envs,
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=self.device,
        )

        self.global_steps = 0
        self.obs_rms = RunningMeanStd(shape=(obs_dim,))
        self.raw_obs = None  # última observación cruda de cada ambiente (persiste entre rollouts)
        self.ep_len = np.zeros(cfg.n_envs, dtype=np.int64)
        self.ep_ret = np.zeros(cfg.n_envs, dtype=np.float64)
        run_name = f"{cfg.env_id}"
        if getattr(cfg, 'use_modified_env', False):
            run_name += f"_modified_{cfg.difficulty}"
        if getattr(cfg, 'terrain', ''):
            run_name += f"_{cfg.terrain}"
        run_name += f"_{int(time.time())}"
        self.writer = SummaryWriter(f"runs/{run_name}")
        print(f" TensorBoard logs: runs/{run_name}")

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

    def _norm(self, x):
        """Normaliza observaciones crudas con las estadísticas móviles (se guardan en el checkpoint)."""
        if self.obs_rms is None:  # modelo antiguo, entrenado sin normalizar
            return np.asarray(x, dtype=np.float32)
        return np.clip((x - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8), -10, 10).astype(np.float32)

    def collect_rollout(self):
        cfg = self.cfg
        device = self.device
        ep_logs = []

        # los ambientes siguen donde quedaron: antes se reiniciaban en cada rollout y se cortaban episodios
        if self.raw_obs is None:
            self.raw_obs, _ = self.envs.reset(seed=cfg.seed)
            self.obs_rms.update(self.raw_obs)
        obs = torch.as_tensor(self._norm(self.raw_obs), device=device)

        ep_len, ep_ret = self.ep_len, self.ep_ret

        self.buffer.ptr = 0

        steps = 0
        while steps < cfg.rollout_steps:
            with torch.no_grad():
                actions, logprobs, _, _ = self.model.sample_action_and_logprob(obs)
                value = self.model.critic_value(obs).squeeze(-1)

            actions_np = actions.cpu().numpy()
            next_obs, rewards, terminated, truncated, infos = self.envs.step(actions_np)
            dones = np.logical_or(terminated, truncated).astype(np.float32)
            self.obs_rms.update(next_obs)

            for i in range(cfg.n_envs):
                ep_len[i] += 1
                ep_ret[i] += rewards[i]
                if dones[i] > 0.5:
                    ep_logs.append((int(self.global_steps + steps*cfg.n_envs + i), float(ep_ret[i]), int(ep_len[i])))
                    ep_len[i] = 0
                    ep_ret[i] = 0.0

            # límite de tiempo (truncated) no es una caída: se suma el valor del estado final
            rewards = np.asarray(rewards, dtype=np.float32).copy()
            trunc_only = np.logical_and(truncated, np.logical_not(terminated))
            if trunc_only.any():
                final = self._norm(np.stack(infos["final_obs"][trunc_only]))
                with torch.no_grad():
                    v_final = self.model.critic_value(torch.as_tensor(final, device=device)).squeeze(-1)
                rewards[trunc_only] += cfg.gamma * v_final.cpu().numpy()

            self.buffer.add_batch(
                obs=obs,
                actions=actions,
                logprobs=logprobs,
                rewards=torch.as_tensor(rewards, dtype=torch.float32, device=device),
                dones=torch.as_tensor(dones, dtype=torch.float32, device=device),
                values=value,
            )

            self.raw_obs = next_obs
            obs = torch.as_tensor(self._norm(next_obs), device=device)
            steps += 1

        with torch.no_grad():
            last_values = self.model.critic_value(obs).squeeze(-1)
        self.buffer.compute_gae(last_values, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)
        if hasattr(self, 'writer'):
            self.writer.flush()
        return ep_logs

    def update(self, global_step):
        cfg = self.cfg
        approx_kl_all = []

        adv = self.buffer.advantages
        self.buffer.advantages = (adv - adv.mean()) / (adv.std() + 1e-8)

        for epoch in range(cfg.update_epochs):
            for obs_b, act_b, logp_old_b, adv_b, ret_b, val_old_b in self.buffer.get(cfg.minibatch_size):
                new_logp_b = self.model.logprob_of_action(obs_b, act_b)
                value_b = self.model.critic_value(obs_b).squeeze(-1)

                ratio = (new_logp_b - logp_old_b).exp()

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()

                v_pred_clipped = val_old_b + torch.clamp(value_b - val_old_b, -cfg.clip_vloss, cfg.clip_vloss)
                v_loss1 = (value_b - ret_b).pow(2)
                v_loss2 = (v_pred_clipped - ret_b).pow(2)
                value_loss = 0.5 * torch.min(v_loss1, v_loss2).mean()

                with torch.no_grad():
                    dist = self.model._normal_dist(obs_b)
                    entropy = dist.entropy().sum(axis=-1).mean()

                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                approx_kl = (logp_old_b - new_logp_b).mean().item()
                approx_kl_all.append(approx_kl)

            if np.mean(approx_kl_all[-(self.buffer.T * self.buffer.N // cfg.minibatch_size + 1):]) > cfg.target_kl:
                break
        
        self.writer.add_scalar('losses/policy_loss', policy_loss.item(), global_step)
        self.writer.add_scalar('losses/value_loss', value_loss.item(), global_step)
        self.writer.add_scalar('losses/entropy', entropy.item(), global_step)
        self.writer.add_scalar('losses/approx_kl', np.mean(approx_kl_all), global_step)
        self.writer.flush()  # Forzar escritura
        if global_step % cfg.log_interval == 0:
            print(f"[{global_step}] policy_loss: {policy_loss.item():.4f}  "
                  f"value_loss: {value_loss.item():.4f}  "
                  f"entropy: {entropy.item():.3f}  "
                  f"approx_kl: {np.mean(approx_kl_all):.5f}")

    def save_model(self, path):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        torch.save({
            'model_state': self.model.state_dict(),
            'obs_rms': self._obs_rms_state(),
            'config': asdict(self.cfg)
        }, path)
    
    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state'])
        self._load_obs_rms(checkpoint)

    def _obs_rms_state(self):
        if self.obs_rms is None:
            return None
        return {'mean': self.obs_rms.mean, 'var': self.obs_rms.var, 'count': self.obs_rms.count}

    def _load_obs_rms(self, checkpoint):
        st = checkpoint.get('obs_rms')
        if st is None:
            print(" Modelo sin estadísticas de normalización (versión anterior): se usan observaciones crudas")
            self.obs_rms = None
        else:
            self.obs_rms = RunningMeanStd(shape=st['mean'].shape)
            self.obs_rms.mean, self.obs_rms.var, self.obs_rms.count = st['mean'], st['var'], st['count']
    
    @torch.no_grad()
    def evaluate(self, episodes=5, render=True, use_modified_env=False, difficulty='medium'):
        render_mode = "human" if render else None
        
        if use_modified_env:
            print(f"\n  Evaluando en ambiente MODIFICADO (dificultad: {difficulty})")
            eval_env = make_challenging_humanoid(
                difficulty=difficulty,
                wind=True,
                slippery=True,
                slope=False,
                render_mode=render_mode,
                width=1024,
                height=800
            )
        else:
            print(f"\n Evaluando en ambiente NORMAL")
            eval_env = gym.make(self.cfg.env_id, render_mode=render_mode, width=1024, height=800)
        
        episode_rewards = []
        episode_lengths = []
        
        for ep in range(episodes):
            obs, _ = eval_env.reset()
            done = False
            total_reward = 0
            steps = 0
            
            while not done:
                obs_tensor = torch.as_tensor(self._norm(obs), device=self.device)
                with torch.no_grad():
                    action = self.model.actor(obs_tensor.unsqueeze(0))
                    action = torch.tanh(action) * self.model.action_scale + self.model.action_bias
                    action = action.squeeze(0).cpu().numpy()
                
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                done = terminated or truncated
                total_reward += reward
                steps += 1
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            status = "CAIDA" if terminated else "TIEMPO"
            print(f"Episodio {ep+1}: Reward = {total_reward:7.2f} | Steps = {steps:4d} {status}")
        
        eval_env.close()
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        print(f"\n Reward promedio: {mean_reward:.2f} ± {std_reward:.2f}")
        return mean_reward, std_reward

    def save_checkpoint(self, path, global_steps, additional_info=None):
        dirpath = os.path.dirname(path)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        
        checkpoint = {
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'global_steps': global_steps,
            'obs_rms': self._obs_rms_state(),
            'scheduler_state': self.scheduler.state_dict() if self.scheduler else None,
            'config': asdict(self.cfg),
            'rng_states': {
                'torch': torch.get_rng_state(),
                'torch_cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                'numpy': np.random.get_state(),
            }
        }
        
        if additional_info:
            checkpoint['additional_info'] = additional_info
        
        torch.save(checkpoint, path)
        print(f" Checkpoint guardado: {path} (pasos: {global_steps})")
    
    def _add_inputs(self, checkpoint):
        """Adapta un modelo con menos entradas (sin visión del terreno): las nuevas parten con peso 0,
        así que al comienzo actúa igual que antes."""
        extra = self.buffer.obs.shape[-1] - checkpoint['model_state']['actor.0.weight'].shape[1]
        if extra == 0:
            return
        pad = lambda w: torch.cat([w, w.new_zeros(w.shape[0], extra)], dim=1)
        names = [n for n, _ in self.model.named_parameters()]
        for name in ('actor.0.weight', 'critic.0.weight'):
            checkpoint['model_state'][name] = pad(checkpoint['model_state'][name])
            adam = checkpoint['optimizer_state']['state'][names.index(name)]
            adam['exp_avg'], adam['exp_avg_sq'] = pad(adam['exp_avg']), pad(adam['exp_avg_sq'])
        rms = checkpoint['obs_rms']
        rms['mean'], rms['var'] = np.append(rms['mean'], np.zeros(extra)), np.append(rms['var'], np.ones(extra))
        print(f"  Se agregaron {extra} entradas con peso 0")

    def load_checkpoint(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"No se encontró checkpoint en: {path}")
        
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self._add_inputs(checkpoint)
        
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self._load_obs_rms(checkpoint)
        # sin esto, al reanudar el learning rate volvía a empezar (warmup y coseno desde cero)
        if self.scheduler and checkpoint.get('scheduler_state'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state'])
        
        if 'rng_states' in checkpoint:
            # .cpu(): map_location los mueve a la GPU y PyTorch los exige en CPU
            torch.set_rng_state(checkpoint['rng_states']['torch'].cpu())
            if checkpoint['rng_states']['torch_cuda'] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(checkpoint['rng_states']['torch_cuda'].cpu())
            np.random.set_state(checkpoint['rng_states']['numpy'])
        
        global_steps = checkpoint.get('global_steps', 0)
        
        print(f" Checkpoint cargado: {path}")
        print(f"  Pasos globales: {global_steps}")
        
        if 'additional_info' in checkpoint:
            print(f"  Info adicional: {checkpoint['additional_info']}")
        
        return global_steps
    
    def train(self, resume_from=None):
        cfg = self.cfg
        
        if resume_from and os.path.exists(resume_from):
            global_steps = self.load_checkpoint(resume_from)
            print(f" Continuando entrenamiento desde paso {global_steps}")
        else:
            global_steps = 0
            print(f" Iniciando entrenamiento desde cero")
        
        if self.obs_rms is None:
            raise ValueError("Este modelo es anterior a la normalización de observaciones; entrena desde cero.")

        start, start_steps = time.time(), global_steps
        steps_per_rollout = cfg.rollout_steps * cfg.n_envs
        
        checkpoint_dir = "checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        save_interval = cfg.total_timesteps // 10
        next_save = global_steps + save_interval
        
        update_count = 0

        while global_steps < cfg.total_timesteps:
            logs = self.collect_rollout()
            
            self.global_steps = global_steps
            
            if logs:
                for step_x, ep_ret, ep_len in logs:
                    self.writer.add_scalar('charts/episode_return', ep_ret, step_x)
                    self.writer.add_scalar('charts/episode_length', ep_len, step_x)
                
                last_step, last_ret, last_len = logs[-1]
                elapsed = time.time() - start
                steps_per_sec = (global_steps - start_steps) / elapsed if elapsed > 0 else 0
                
                level = ""
                if getattr(cfg, 'terrain', ''):
                    terrain_level = np.atleast_1d(np.mean(self.envs.get_attr('level'), axis=0))
                    for i, x in enumerate(terrain_level):  # terrain_skills tiene un nivel por habilidad
                        name = f"_{SkillTerrainWrapper.SKILLS[i]}" if len(terrain_level) > 1 else ""
                        self.writer.add_scalar('charts/terrain_level' + name, x, last_step)
                    level = f"nivel={'/'.join(f'{x:.2f}' for x in terrain_level)} "
                print(f"[steps {last_step}] return={last_ret:.2f} len={last_len} {level}"
                      f"({steps_per_sec:.0f} steps/s)")
            
            self.update(global_steps)
            global_steps += steps_per_rollout
            
            update_count += 1
            if self.use_scheduler:
                self.scheduler.step()
                current_lr = self.scheduler.get_last_lr()[0]
                self.writer.add_scalar('charts/learning_rate', current_lr, global_steps)

            if global_steps >= next_save:
                checkpoint_path = os.path.join(
                    checkpoint_dir, 
                    f"checkpoint_{global_steps}.pt"
                )
                self.save_checkpoint(
                    checkpoint_path, 
                    global_steps,
                    additional_info={'elapsed_time': time.time() - start}
                )
                next_save += save_interval
        
        final_checkpoint = os.path.join(checkpoint_dir, "checkpoint_final.pt")
        self.save_checkpoint(final_checkpoint, global_steps)
        
        print(f" Entrenamiento terminado en {time.time()-start:.1f}s")
        self.envs.close()
        self.writer.close()


#Utilidades para checkpoints

def list_checkpoints(checkpoint_dir="checkpoints"):
    if not os.path.exists(checkpoint_dir):
        print(f"No existe el directorio: {checkpoint_dir}")
        return []
    
    checkpoints = []
    for fname in sorted(os.listdir(checkpoint_dir)):
        if fname.endswith('.pt'):
            path = os.path.join(checkpoint_dir, fname)
            try:
                ckpt = torch.load(path, map_location='cpu', weights_only=False)
                checkpoints.append({
                    'path': path,
                    'filename': fname,
                    'global_steps': ckpt.get('global_steps', 'unknown'),
                    'size_mb': os.path.getsize(path) / (1024**2)
                })
            except Exception as e:
                print(f"Error leyendo {fname}: {e}")
    
    return checkpoints

def print_checkpoint_info(checkpoint_dir="checkpoints"):
    checkpoints = list_checkpoints(checkpoint_dir)
    
    if not checkpoints:
        print("No se encontraron checkpoints.")
        return
    
    print(f"\n{'='*70}")
    print(f"CHECKPOINTS DISPONIBLES ({len(checkpoints)})")
    print(f"{'='*70}")
    print(f"{'Archivo':<30} {'Pasos':<15} {'Tamaño (MB)':<15}")
    print(f"{'-'*70}")
    
    for ckpt in checkpoints:
        print(f"{ckpt['filename']:<30} {str(ckpt['global_steps']):<15} {ckpt['size_mb']:.2f}")
    
    print(f"{'='*70}\n")

def get_latest_checkpoint(checkpoint_dir="checkpoints"):
    checkpoints = list_checkpoints(checkpoint_dir)
    
    if not checkpoints:
        return None
    
    valid_ckpts = [c for c in checkpoints if isinstance(c['global_steps'], int)]
    if not valid_ckpts:
        return None
    
    latest = max(valid_ckpts, key=lambda x: x['global_steps'])
    return latest['path']

# Main
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Entrenar o evaluar agente PPO para Humanoid-v5')
    parser.add_argument('--mode', type=str, default='auto', 
                       choices=['train', 'resume', 'eval', 'eval_modified', 'compare', 'auto'],
                       help='''
                       train: entrenar desde cero
                       resume: continuar desde último checkpoint
                       eval: evaluar modelo en ambiente normal
                       eval_modified: evaluar en ambiente modificado
                       compare: comparar normal vs modificado
                       auto: detecta automáticamente (default)
                       ''')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Ruta específica del checkpoint/modelo')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Número de episodios para evaluación')
    parser.add_argument('--difficulty', type=str, default='medium',
                       choices=['easy', 'medium', 'hard', 'extreme'],
                       help='Dificultad del ambiente modificado')
    parser.add_argument('--no-render', action='store_true',
                       help='Desactivar visualización')
    parser.add_argument('--env', type=str, default='modified', choices=['normal', 'modified', *TERRAINS],
                       help='Ambiente de entrenamiento: normal, modified (viento y suelo resbaladizo) o terrain '
                            '(viento, fricción, pendiente y obstáculos al azar, con dificultad progresiva); '
                            'terrain_hard agrega escaleras y límites más altos; terrain_vision es terrain_hard '
                            'y el agente ve la altura del suelo por delante')
    parser.add_argument('--total_steps', type=int, default=10_000_000,
                       help='Pasos totales de entrenamiento')
    args = parser.parse_args()
    if args.total_steps < 1:
        parser.error('--total_steps debe ser al menos 1')
    
    @dataclass
    class PPOConfig:
        env_id: str = "Humanoid-v5"
        total_timesteps: int = args.total_steps
        rollout_steps: int = 512              # por ambiente: 512 x 4 = 2048 muestras por actualización, como antes
        update_epochs: int = 10
        minibatch_size: int = 256
        ent_coef: float = 0.01
        clip_coef: float = 0.2
        clip_vloss: float = 10.0
        vf_coef: float = 0.5
        target_kl: float = 0.01
        lr: float = 1e-4
        hidden: int = 512
        max_grad_norm: float = 1.0
        n_envs: int = 4                       # antes 1; 4 = núcleos de CPU de Kaggle
        seed: int = 42
        reward_scaling: float = 0.01
        gamma: float = 0.995
        gae_lambda: float = 0.95
        log_interval: int = 1
        use_lr_scheduler: bool = True
        lr_warmup_updates: int = 10
        use_modified_env: bool = args.env == 'modified'
        difficulty: str = 'medium'
        terrain: str = args.env if args.env in TERRAINS else ''
        device: str = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = PPOConfig()
    agent = PPOAgent(cfg)
    
    #MODO: EVALUAR EN AMBIENTE MODIFICADO
    if args.mode == 'eval_modified':
        print("\n" + "="*70)
        print("MODO: EVALUACIÓN EN AMBIENTE MODIFICADO")
        print("="*70)
        
        if args.checkpoint:
            model_path = args.checkpoint
        else:
            if os.path.exists("modelo_humanoid_modified_medium.pt"):
                model_path = "modelo_humanoid_modified_medium.pt"
            else:
                model_path = get_latest_checkpoint()
                if not model_path:
                    print(" ERROR: No se encontró ningún modelo")
                    exit(1)
        
        if not os.path.exists(model_path):
            print(f" ERROR: No existe el modelo: {model_path}")
            exit(1)
        
        print(f" Modelo: {model_path}")
        print(f"  Dificultad: {args.difficulty}")
        print(f" Episodios: {args.episodes}\n")
        
        if 'checkpoint' in model_path:
            agent.load_checkpoint(model_path)
        else:
            agent.load_model(model_path)
        
        agent.evaluate(
            episodes=args.episodes, 
            render=not args.no_render,
            use_modified_env=True,
            difficulty=args.difficulty
        )
    #MODO AUTO
    elif args.mode == 'auto':
        print("\n" + "="*70)
        print("MODO AUTO: Detectando estado...")
        print("="*70)
        
        latest_checkpoint = get_latest_checkpoint()
        final_model = "modelo_humanoid_171225.pt"
        
        if os.path.exists(final_model):
            print(f" Se encontró modelo final: {final_model}")
            print("  Iniciando modo EVALUACIÓN\n")
            agent.load_model(final_model)
            agent.evaluate(episodes=args.episodes, render=not args.no_render)
            
        elif latest_checkpoint:
            print(f" Se encontró checkpoint: {latest_checkpoint}")
            ckpt_info = torch.load(latest_checkpoint, map_location='cpu', weights_only=False)
            steps = ckpt_info.get('global_steps', 0)
            print(f"  Pasos: {steps:,} / {cfg.total_timesteps:,}")
            
            if steps >= cfg.total_timesteps:
                print("  Iniciando modo EVALUACIÓN\n")
                agent.load_checkpoint(latest_checkpoint)
                agent.evaluate(episodes=args.episodes, render=not args.no_render)
            else:
                print("  Iniciando modo RESUME\n")
                agent.train(resume_from=latest_checkpoint)
                agent.save_model(final_model)
        else:
            print("  Iniciando modo TRAIN\n")
            agent.train(resume_from=None)
            agent.save_model(final_model)

    #MODO TRAIN
    elif args.mode == 'train':
        print("\n" + "="*70)
        print("MODO TRAIN: Entrenamiento desde cero")
        print("="*70)
        
        agent.train(resume_from=None)
        agent.save_model("modelo_humanoid_test.pt")
        print("\n Modelo guardado: modelo_humanoid_test.pt")
    
    #MODO RESUME
    elif args.mode == 'resume':
        print("\n" + "="*70)
        print("MODO RESUME: Continuar entrenamiento")
        print("="*70)
        
        if args.checkpoint:
            checkpoint_path = args.checkpoint
        else:
            checkpoint_path = get_latest_checkpoint()
            if not checkpoint_path and os.path.exists("modelo_humanoid_modified_easy.pt") and cfg.use_modified_env:
                print(" No se encontró checkpoint, pero existe modelo entrenado")
                print(f"   Dificultad: {cfg.difficulty}")
                print(f"   Cargando: modelo_humanoid_test.pt\n")
                
                agent.load_model("modelo_humanoid_test.pt")
                agent.train(resume_from=None) 
                agent.save_model(f"modelo_humanoid_modified_{cfg.difficulty}.pt")
                print(f"\n Modelo fine-tuned guardado: modelo_humanoid_modified_{cfg.difficulty}.pt")
                exit(0)
            
            if not checkpoint_path:
                print(" ERROR: No se encontraron checkpoints")
                exit(1)
        
        if not os.path.exists(checkpoint_path):
            print(f" ERROR: No existe: {checkpoint_path}")
            exit(1)
        
        ckpt_info = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        steps = ckpt_info.get('global_steps', 0)
        print(f" Checkpoint: {checkpoint_path}")
        print(f" Pasos completados: {steps:,} / {cfg.total_timesteps:,}")
        print(f" Progreso: {steps/cfg.total_timesteps*100:.1f}%")
        
        if cfg.use_modified_env:
            print(f"  Entrenando en ambiente MODIFICADO (dificultad: {cfg.difficulty})")
        
        print()
        
        agent.train(resume_from=checkpoint_path)
        
        # Guardar con nombre apropiado
        if cfg.use_modified_env:
            model_name = f"modelo_humanoid_modified_{cfg.difficulty}.pt"
        elif cfg.terrain:
            model_name = f"modelo_humanoid_{cfg.terrain}.pt"
        else:
            model_name = "modelo_humanoid_181225.pt"
        
        agent.save_model(model_name)
        print(f"\n Modelo guardado: {model_name}")
    
    #MODO EVAL
    elif args.mode == 'eval':
        print("\n" + "="*70)
        print("MODO EVAL: Evaluación en ambiente normal")
        print("="*70)
        
        if args.checkpoint:
            model_path = args.checkpoint
        else:
            if os.path.exists("modelo_humanoid_test.pt"):
                model_path = "modelo_humanoid_test.pt"
            else:
                model_path = get_latest_checkpoint()
                if not model_path:
                    print(" ERROR: No se encontró ningún modelo")
                    exit(1)
        
        if not os.path.exists(model_path):
            print(f" ERROR: No existe: {model_path}")
            exit(1)
        
        if 'checkpoint' in model_path:
            agent.load_checkpoint(model_path)
        else:
            agent.load_model(model_path)
        
        agent.evaluate(episodes=args.episodes, render=not args.no_render)


"""
 EVALUACIÓN EN AMBIENTE MODIFICADO:
--------------------------------------
# Con visualización (recomendado para ver el efecto)
python ppo_funcional_vectorized.py --mode eval_modified --difficulty medium

EVALUACIÓN NORMAL:
---------------------
python ppo_funcional_vectorized.py --mode eval

ENTRENAMIENTO:
------------------
# Desde cero (por defecto: ambiente modificado, 10 millones de pasos)
python ppo_funcional_vectorized.py --mode train

# Desde cero en el ambiente normal, 5 millones de pasos
python ppo_funcional_vectorized.py --mode train --env normal --total_steps 5000000

# Adaptar al terreno variable un modelo que ya camina (de 5M a 10M pasos)
python ppo_funcional_vectorized.py --mode resume --env terrain --total_steps 10000000 --checkpoint checkpoints/checkpoint_5001216.pt

# Continuar desde checkpoint (con los mismos --env y --total_steps del entrenamiento)
python ppo_funcional_vectorized.py --mode resume
"""