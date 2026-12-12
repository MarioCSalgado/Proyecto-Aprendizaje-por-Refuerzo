import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv
import time
import numpy as np
import torch
import mujoco
from sac import CONFIG, device, load_latest

# ==============================================================================
# 🩹 PARCHE DE COMPATIBILIDAD
# ==============================================================================
try:
    if not hasattr(mujoco.MjData, 'solver_iter'):
        mujoco.MjData.solver_iter = property(lambda self: self.solver_niter)
    print("✅ Parche de MuJoCo aplicado correctamente.")
except Exception as e:
    print(f"⚠️ No se pudo aplicar el parche: {e}")

# ==============================================================================
# 🌪️ CONFIGURACIÓN DE VIENTO
# ==============================================================================
# [X, Y, Z] en Newtons. 
# X: Hacia adelante/atrás, Y: Lateral, Z: Arriba/Abajo
VIENTO_FUERZA = np.array([25.0, 0.0, 0.0]) # 40N es una ráfaga decente
APLICAR_VIENTO = True 

def main():
    print("🚀 Iniciando Visualizador con VIENTO...")

    # 1. Crear Entorno y cargar el último checkpoint de sac.py (política + normalización)
    raw_env = gym.make(CONFIG["env_name"], render_mode="human")
    env, policy, step = load_latest(DummyVecEnv([lambda: raw_env]))
    print(f"   ✅ Modelo cargado: {CONFIG['model_dir']}/policy_{step}.pth")

    # Obtener acceso directo a MuJoCo
    # env.envs[0] accede al entorno real dentro del DummyVecEnv
    unwrapped_env = env.envs[0].unwrapped
    model_mj = unwrapped_env.model
    data_mj = unwrapped_env.data
    
    # Buscar el ID del torso para aplicarle el viento
    torso_id = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, 'torso')

    print(f"\n✅ Sistema listo. Viento activo: {APLICAR_VIENTO} (Fuerza: {VIENTO_FUERZA}N)")

    obs = env.reset()
    try:
        while True:
            # --- LÓGICA DE VIENTO ---
            if APLICAR_VIENTO:
                # xfrc_applied es un array de (nbody, 6) -> [FX, FY, FZ, TX, TY, TZ]
                data_mj.xfrc_applied[torso_id][:3] = VIENTO_FUERZA
            
            with torch.no_grad():  # acción determinista: tanh(mu) escalada
                _, _, action = policy.sample(torch.as_tensor(obs, dtype=torch.float32, device=device))
            obs, rewards, dones, infos = env.step(action.cpu().numpy())
            
            # Nota: MuJoCo limpia xfrc_applied automáticamente después de mj_step, 
            # por eso lo reasignamos en cada iteración del bucle.

            time.sleep(0.016) # ~60 FPS
            
    except KeyboardInterrupt:
        print("\n👋 Cerrando.")
    finally:
        env.close()

if __name__ == "__main__":
    main()