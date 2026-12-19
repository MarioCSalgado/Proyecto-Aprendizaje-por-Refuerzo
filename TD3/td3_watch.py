import torch
import gymnasium as gym
import argparse
from pathlib import Path
from td3_train import Actor, make_env_fn, TD3Config, RunningNorm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--target_steps", type=int, help="usa el td3_step_* más cercano a este paso")
    ap.add_argument("--best", action="store_true", help="usa td3_best.pt, el modelo con la mejor evaluación")
    ap.add_argument("--episodes", type=int, default=3)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    if args.best:
        ckpt = run_dir / "td3_best.pt"
    elif args.target_steps is not None:
        ckpts = sorted((run_dir / "checkpoints").glob("td3_step_*.pt"))

        def step_from_name(p):
            return int(p.stem.replace("td3_step_", ""))

        ckpt = min(ckpts, key=lambda p: abs(step_from_name(p) - args.target_steps))
    else:
        ap.error("indica --target_steps o --best")
    data = torch.load(ckpt, map_location="cpu", weights_only=False)
    # .get: los checkpoints antiguos pueden no traer estos campos
    print(f"[Info] usando {ckpt.name} (paso {data.get('step')}, mejor eval (peor episodio) hasta ahí {data.get('best_return')})")

    # mismo ambiente y recompensa con que se entrenó (se ignoran campos de versiones anteriores)
    cfg = TD3Config(**{k: v for k, v in data["cfg"].items() if k in TD3Config.__dataclass_fields__})
    print("[Watch] env =", cfg.env_id, "| stage =", cfg.stage, "| ignore_env_reward =", cfg.ignore_env_reward)
    env_fn = make_env_fn(cfg)

    env = env_fn(render_mode="human")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_limit = float(env.action_space.high[0])

    actor = Actor(obs_dim, act_dim, act_limit, cfg.hidden)
    actor.load_state_dict(data["actor"])
    actor.eval()

    if "obs_norm" in data:
        norm = RunningNorm(obs_dim)
        norm.load_state_dict(data["obs_norm"])
    else:  # checkpoints anteriores a la normalización: observaciones crudas
        norm = lambda o: o

    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False
        ep_ret = 0

        while not done:
            with torch.no_grad():
                act = actor(torch.as_tensor(norm(obs), dtype=torch.float32).unsqueeze(0)).numpy()[0]
            obs, r, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            ep_ret += r

        print(f"Episode {ep+1}: return={ep_ret:.2f}")

    env.close()

if __name__ == "__main__":
    main()
