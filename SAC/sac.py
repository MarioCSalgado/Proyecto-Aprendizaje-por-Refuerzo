import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
import sys
import pickle
import random
import glob
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from tqdm import tqdm

# ==============================================================================
# 1. CONFIGURACIÓN
# ==============================================================================
CONFIG = {
    "env_name": "Humanoid-v5",           # antes v4 (daba el bonus de "sano" aun caído)
    "terrain": False,                    # True: terreno por partes (terrain_skills de PPO); continúa el último checkpoint
    "total_steps": 1000000,
    "start_steps": 10_000,
    "batch_size": 256,
    "buffer_size": 1_000_000,
    "lr": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "hidden_dim": [400, 300],
    "save_freq": 100_000,
    "max_grad_norm": 10.0,               # antes 0.5: frenaba al crítico (valores Q de miles)
    "log_dir": "./logs_sac_propio",
    "model_dir": "./models_sac_propio"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================================================================
# 2. REDES NEURONALES 
# ==============================================================================
def weights_init_ortho(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
        torch.nn.init.constant_(m.bias, 0)

class SoftQNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super(SoftQNetwork, self).__init__()
        def create_q():
            return nn.Sequential(
                nn.Linear(num_inputs + num_actions, CONFIG["hidden_dim"][0]), nn.ReLU(),
                nn.Linear(CONFIG["hidden_dim"][0], CONFIG["hidden_dim"][1]), nn.ReLU(),
                nn.Linear(CONFIG["hidden_dim"][1], 1)
            )
        self.q1 = create_q()
        self.q2 = create_q()
        self.apply(weights_init_ortho)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        return self.q1(sa), self.q2(sa)

class GaussianPolicy(nn.Module):
    def __init__(self, num_inputs, num_actions, action_space):
        super(GaussianPolicy, self).__init__()
        self.base = nn.Sequential(
            nn.Linear(num_inputs, CONFIG["hidden_dim"][0]), nn.ReLU(),
            nn.Linear(CONFIG["hidden_dim"][0], CONFIG["hidden_dim"][1]), nn.ReLU()
        )
        self.mu = nn.Linear(CONFIG["hidden_dim"][1], num_actions)
        self.log_std = nn.Linear(CONFIG["hidden_dim"][1], num_actions)
        self.apply(weights_init_ortho)

        self.action_scale = torch.tensor((action_space.high - action_space.low) / 2., dtype=torch.float32).to(device)
        self.action_bias = torch.tensor((action_space.high + action_space.low) / 2., dtype=torch.float32).to(device)

    def forward(self, state):
        x = self.base(state)
        mu = self.mu(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        return mu, log_std

    def sample(self, state):
        mu, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        x_t = normal.rsample() 
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        return action, log_prob.sum(1, keepdim=True), torch.tanh(mu) * self.action_scale + self.action_bias

# ==============================================================================
# 3. REPLAY BUFFER
# ==============================================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.pos = 0

    def push(self, state, action, reward, next_state, mask):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.pos] = (state, action, reward, next_state, mask)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, mask = map(np.stack, zip(*batch))
        return state, action, reward, next_state, mask

    def __len__(self):
        return len(self.buffer)

# ==============================================================================
# 4. AGENTE SAC 
# ==============================================================================
class SACAgent:
    def __init__(self, num_inputs, action_space):
        self.critic = SoftQNetwork(num_inputs, action_space.shape[0]).to(device)
        self.critic_target = SoftQNetwork(num_inputs, action_space.shape[0]).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=CONFIG["lr"])

        self.policy = GaussianPolicy(num_inputs, action_space.shape[0], action_space).to(device)
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=CONFIG["lr"])

        self.target_entropy = -torch.prod(torch.Tensor(action_space.shape).to(device)).item()
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=CONFIG["lr"])

    def select_action(self, state):
        state = torch.FloatTensor(state).to(device).unsqueeze(0)
        action, _, _ = self.policy.sample(state)
        return action.detach().cpu().numpy().flatten()

    def update(self, memory, normalize):
        """normalize: normaliza las observaciones crudas del buffer con las estadísticas actuales."""
        state, action, reward, next_state, mask = memory.sample(CONFIG["batch_size"])
        
        state = torch.FloatTensor(normalize(state)).to(device)
        action = torch.FloatTensor(action).to(device)
        reward = torch.FloatTensor(reward).to(device).unsqueeze(1)
        next_state = torch.FloatTensor(normalize(next_state)).to(device)
        mask = torch.FloatTensor(mask).to(device).unsqueeze(1)

        with torch.no_grad():
            next_action, next_log_pi, _ = self.policy.sample(next_state)
            q1_target, q2_target = self.critic_target(next_state, next_action)
            min_target_q = torch.min(q1_target, q2_target) - torch.exp(self.log_alpha) * next_log_pi
            target_q = reward + mask * CONFIG["gamma"] * min_target_q

        curr_q1, curr_q2 = self.critic(state, action)
        q_loss = F.mse_loss(curr_q1, target_q) + F.mse_loss(curr_q2, target_q)
        self.critic_opt.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), CONFIG["max_grad_norm"])
        self.critic_opt.step()

        pi, log_pi, _ = self.policy.sample(state)
        q1_pi, q2_pi = self.critic(state, pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        policy_loss = (torch.exp(self.log_alpha).detach() * log_pi - min_q_pi).mean()
        
        self.policy_opt.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), CONFIG["max_grad_norm"])
        self.policy_opt.step()

        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        for lp, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
            tp.data.copy_(tp.data * (1.0 - CONFIG["tau"]) + lp.data * CONFIG["tau"])

        return q_loss.item(), policy_loss.item(), torch.exp(self.log_alpha).item()


def load_latest(env, step=None):
    """Carga el último checkpoint de CONFIG['model_dir'], o el del paso `step`, para evaluar
    (lo usan visualize_sac.py, viento.py y eval_sac.py).
    Recibe un DummyVecEnv y devuelve (env normalizado, política, paso)."""
    files = glob.glob(f"{CONFIG['model_dir']}/policy_*.pth")
    if not files:
        raise FileNotFoundError(f"No hay policy_*.pth en {CONFIG['model_dir']}. Entrena primero con sac.py.")
    if step is None:
        step = max(int(f.split('_')[-1].split('.')[0]) for f in files)

    env = VecNormalize.load(f"{CONFIG['model_dir']}/vec_normalize_{step}.pkl", env)
    env.training = False
    env.norm_reward = False

    policy = GaussianPolicy(env.observation_space.shape[0], env.action_space.shape[0], env.action_space).to(device)
    policy.load_state_dict(torch.load(f"{CONFIG['model_dir']}/policy_{step}.pth", map_location=device))
    policy.eval()
    return env, policy, step

# ==============================================================================
# 5. ENTRENAMIENTO CON REINICIO (RESUME)
# ==============================================================================
WIND = slice(270, 276)  # fuerza externa sobre el torso en la observación de Humanoid-v5


def add_inputs(policy, state, norm, extra):
    """Adapta un checkpoint entrenado sin ver el terreno: agrega `extra` observaciones después de las que ya tenía.
    Parten con peso 0, así que al comienzo actúa igual que antes.
    Las entradas del viento también parten de nuevo: en plano casi siempre valen 0, y la red reaccionaba mal a ellas."""
    rms, at = norm.obs_rms, len(norm.obs_rms.mean)
    calm = -rms.mean[WIND] / np.sqrt(rms.var[WIND] + norm.epsilon)  # lo que la red recibía sin viento
    def widen(d, key):
        w = d[key]
        if key.endswith("weight"):
            d[key.replace("weight", "bias")] += w[:, WIND] @ torch.as_tensor(calm, dtype=w.dtype, device=w.device)
        d[key] = torch.cat([w[:, :at], w.new_zeros(len(w), extra), w[:, at:]], dim=1)
        d[key][:, WIND] = 0
    widen(policy, "base.0.weight")
    if state:
        for net in ("critic", "critic_target"):
            widen(state[net], "q1.0.weight")
            widen(state[net], "q2.0.weight")
        q2_first = len(state["critic"]) // 2  # Adam numera los parámetros: primero los de q1 y después los de q2
        for opt, i in (("policy_opt", 0), ("critic_opt", 0), ("critic_opt", q2_first)):
            widen(state[opt]["state"][i], "exp_avg")
            widen(state[opt]["state"][i], "exp_avg_sq")
    rms.mean, rms.var = np.append(rms.mean, np.zeros(extra)), np.append(rms.var, np.ones(extra))
    rms.mean[WIND], rms.var[WIND] = 0, 10.0 ** 2  # 30 N quedan en 3 desviaciones


def make_env():
    if not CONFIG["terrain"]:
        return gym.make(CONFIG["env_name"])
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "PPO"))
    from ppo_funcional_vectorized import TERRAINS
    return TERRAINS["terrain_skills"]()


def save_checkpoint(agent, env, step):
    d = CONFIG["model_dir"]
    level = env.venv.envs[0].env.level if CONFIG["terrain"] else None  # nivel de cada habilidad del terreno
    torch.save(agent.policy.state_dict(), f"{d}/policy_{step}.pth")  # lo que usan visualize_sac.py y viento.py
    torch.save({  # el resto, para reanudar sin perder el crítico ni la entropía
        "critic": agent.critic.state_dict(),
        "critic_target": agent.critic_target.state_dict(),
        "log_alpha": agent.log_alpha.detach().clone(),
        "critic_opt": agent.critic_opt.state_dict(),
        "policy_opt": agent.policy_opt.state_dict(),
        "alpha_opt": agent.alpha_opt.state_dict(),
        "level": level,
    }, f"{d}/train_state_{step}.pth")
    env.save(f"{d}/vec_normalize_{step}.pkl")
    print(f"\n💾 Checkpoint guardado en paso {step}" + (f" | nivel={np.round(level, 2)}" if CONFIG["terrain"] else ""))


def train():
    print(f"🚀 Iniciando/Reiniciando entrenamiento en {device}")
    os.makedirs(CONFIG["model_dir"], exist_ok=True)
    os.makedirs(CONFIG["log_dir"], exist_ok=True)

    # Entorno inicial. norm_reward=False: el buffer guardaba recompensas normalizadas con
    # estadísticas que van cambiando, y el crítico aprendía de valores inconsistentes.
    env = DummyVecEnv([make_env])
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.)

    agent = SACAgent(env.observation_space.shape[0], env.action_space)
    memory = ReplayBuffer(CONFIG["buffer_size"])
    writer = SummaryWriter(CONFIG["log_dir"])

    # --- LÓGICA DE REINICIO ---
    start_step = 0
    policy_files = glob.glob(f"{CONFIG['model_dir']}/policy_*.pth")
    if policy_files:
        start_step = max(int(f.split('_')[-1].split('.')[0]) for f in policy_files)
        d = CONFIG["model_dir"]
        print(f"♻️ Reanudando desde paso {start_step}...")
        policy = torch.load(f"{d}/policy_{start_step}.pth", map_location=device)
        state_path = f"{d}/train_state_{start_step}.pth"
        st = torch.load(state_path, map_location=device, weights_only=False) if os.path.exists(state_path) else None
        with open(f"{d}/vec_normalize_{start_step}.pkl", "rb") as f:
            norm = pickle.load(f)

        extra = env.observation_space.shape[0] - len(norm.obs_rms.mean)
        if extra:
            add_inputs(policy, st, norm, extra)
            norm.observation_space = env.observation_space
            print(f"Se agregaron {extra} entradas con peso 0 y se reiniciaron las del viento")

        agent.policy.load_state_dict(policy)
        if st:
            agent.critic.load_state_dict(st["critic"])
            agent.critic_target.load_state_dict(st["critic_target"])
            agent.log_alpha.data.copy_(st["log_alpha"])
            agent.critic_opt.load_state_dict(st["critic_opt"])
            agent.policy_opt.load_state_dict(st["policy_opt"])
            agent.alpha_opt.load_state_dict(st["alpha_opt"])
            if CONFIG["terrain"] and st.get("level") is not None:
                env.venv.envs[0].env.level = st["level"]
        else:
            print("⚠️ Checkpoint de una versión anterior (solo política): el crítico parte de cero.")

        norm.set_venv(env.venv)
        env = norm
        env.training = True

    # muestras antes de actualizar, también al reanudar (el buffer no se guarda); el terreno es nuevo: más variedad
    warmup = CONFIG["start_steps"] * (5 if CONFIG["terrain"] else 1)

    obs = env.reset()
    raw_obs = env.get_original_obs()[0]
    episode_reward = 0

    for step in tqdm(range(start_step, CONFIG["total_steps"]), desc="Entrenando Humanoid", initial=start_step, total=CONFIG["total_steps"]):

        if step < CONFIG["start_steps"] and start_step == 0:
            action = env.action_space.sample().flatten()
        else:
            action = agent.select_action(obs[0])

        next_obs, reward, done, info = env.step([action])

        # El buffer guarda observaciones crudas y se normalizan al muestrear con las estadísticas
        # actuales. Al terminar el episodio, next_obs ya es la del reinicio: la final viene en info.
        raw_next = env.unnormalize_obs(info[0]["terminal_observation"]) if done[0] else env.get_original_obs()[0]
        mask = 0 if done[0] and not info[0].get("TimeLimit.truncated") else 1
        memory.push(raw_obs.astype(np.float32), action, reward[0], raw_next.astype(np.float32), mask)

        obs = next_obs
        raw_obs = env.get_original_obs()[0]
        episode_reward += reward[0]

        if len(memory) >= warmup:
            q_l, p_l, alpha = agent.update(memory, env.normalize_obs)
            if step % 100 == 0:
                writer.add_scalar("Loss/Critic", q_l, step)
                writer.add_scalar("Loss/Policy", p_l, step)
                writer.add_scalar("Stats/Alpha", alpha, step)

        if done[0]:  # DummyVecEnv ya reinició el ambiente
            writer.add_scalar("Rollout/Episode_Reward", episode_reward, step)
            if CONFIG["terrain"]:
                terrain = env.venv.envs[0].env
                for skill, level in zip(terrain.SKILLS, terrain.level):
                    writer.add_scalar(f"Terrain/{skill}", level, step)
            episode_reward = 0

        # Guardado periódico
        if step > start_step and step % CONFIG["save_freq"] == 0:
            save_checkpoint(agent, env, step)

    save_checkpoint(agent, env, CONFIG["total_steps"])
    writer.close()
    print("✅ Entrenamiento completado.")


if __name__ == "__main__":
    train()
