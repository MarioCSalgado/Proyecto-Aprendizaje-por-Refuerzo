"""Comprueba que un SAC entrenado en plano se puede continuar en terreno y reanudar. Uso: python test_sac_terreno.py"""
import os
import pickle
import sys
import tempfile

import numpy as np
import torch

import sac

os.chdir(tempfile.mkdtemp())  # no toca los modelos ya entrenados
sac.CONFIG.update(start_steps=300, total_steps=700)


def load(step):
    d = sac.CONFIG["model_dir"]
    with open(f"{d}/vec_normalize_{step}.pkl", "rb") as f:
        norm = pickle.load(f)
    return torch.load(f"{d}/policy_{step}.pth"), torch.load(f"{d}/train_state_{step}.pth", weights_only=False), norm


sac.train()                                      # piso plano, con actualizaciones
flat, flat_state, flat_norm = load(700)
sac.CONFIG.update(terrain=True, total_steps=1500)
sac.train()                                      # terreno: todavía no junta muestras para actualizar
policy, state, norm = load(1500)
n = flat["base.0.weight"].shape[1]
assert n == 348 and policy["base.0.weight"].shape[1] == len(norm.obs_rms.mean) == 367
for new, old in ((policy, flat), (state["critic"], flat_state["critic"])):
    for name in old:
        if new[name].shape == old[name].shape:
            assert torch.equal(new[name], old[name]), name
        else:                                    # las 19 nuevas en 0, y las acciones siguen al final
            assert torch.equal(new[name][:, :n], old[name][:, :n]) and not new[name][:, n:n + 19].any(), name
            assert torch.equal(new[name][:, n + 19:], old[name][:, n:]), name

level = np.array([0.9, 0.9, 0.9, 1.0, 0.5])
state["level"] = level
torch.save(state, f"{sac.CONFIG['model_dir']}/train_state_1500.pth")
sys.modules["ppo_funcional_vectorized"].SCAN[:] += 4  # mira más lejos: este agente se cae antes de llegar a un obstáculo
sac.CONFIG.update(start_steps=60, total_steps=1900)
sac.train()                                      # reanuda en terreno y actualiza
policy, state, norm = load(1900)
assert 1 < state["level"].sum() < level.sum(), state["level"]  # siguió desde el nivel guardado y bajó con las caídas
assert policy["base.0.weight"][:, n:].any()      # ya usa la altura del suelo
print("ok", level, "->", state["level"])
