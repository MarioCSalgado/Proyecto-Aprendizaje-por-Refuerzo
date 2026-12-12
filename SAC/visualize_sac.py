import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv
import time
import torch
import mujoco # <--- Importante para el parche
from sac import CONFIG, device, load_latest

# ==============================================================================
# 🩹 PARCHE DE COMPATIBILIDAD (CRUCIAL PARA TU ERROR)
# ==============================================================================
# Esto engaña a Gymnasium para que crea que 'solver_iter' existe,
# redirigiéndolo al nuevo nombre 'solver_niter'.
try:
    # Si la clase MjData no tiene solver_iter...
    if not hasattr(mujoco.MjData, 'solver_iter'):
        # ... creamos una propiedad que apunte a solver_niter
        mujoco.MjData.solver_iter = property(lambda self: self.solver_niter)
    print("✅ Parche de MuJoCo aplicado correctamente.")
except Exception as e:
    print(f"⚠️ No se pudo aplicar el parche: {e}")
# ==============================================================================


def main():
    print("🚀 Iniciando Visualizador PRO (Con Parche)...")

    # 1. Crear Entorno
    try:
        raw_env = gym.make(CONFIG["env_name"], render_mode="human")
    except Exception as e:
        print(f"❌ Error creando entorno: {e}")
        return

    # 2. Cargar el último checkpoint de sac.py (política + normalización)
    try:
        env, policy, step = load_latest(DummyVecEnv([lambda: raw_env]))
    except Exception as e:
        print(f"❌ Error cargando modelo: {e}")
        return

    print(f"🧠 Modelo: {CONFIG['model_dir']}/policy_{step}.pth")
    print("\n✅ Sistema listo. ¡Acción!")

    # 5. Bucle
    obs = env.reset()
    
    try:
        while True:
            with torch.no_grad():  # acción determinista: tanh(mu) escalada
                _, _, action = policy.sample(torch.as_tensor(obs, dtype=torch.float32, device=device))
            obs, rewards, dones, infos = env.step(action.cpu().numpy())
            time.sleep(0.016) # 60 FPS
            
    except KeyboardInterrupt:
        print("\n👋 Cerrando.")
    finally:
        env.close()

if __name__ == "__main__":
    main()