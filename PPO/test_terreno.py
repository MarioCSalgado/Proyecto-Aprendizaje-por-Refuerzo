"""Comprueba que TerrainWrapper aplica de verdad cada dificultad. Uso: python test_terreno.py"""
import mujoco
import numpy as np

from ppo_funcional_vectorized import SCAN, TERRAINS, HardTerrainWrapper, TerrainWrapper, ground_height


def rest_height(env, x):
    """Suelta un pie sobre x y devuelve la altura del punto de contacto más alto con el suelo."""
    u = env.unwrapped
    foot = u.model.geom("right_foot").id
    qpos = u.init_qpos.copy()
    qpos[0] = x
    for z in np.arange(2.2, 1.0, -0.002):
        qpos[2] = z
        u.set_state(qpos, np.zeros(u.model.nv))
        for c in u.data.contact[:u.data.ncon]:
            if foot in c.geom and min(c.geom) in env.ground:
                return c.pos[2], c.friction[0]
    raise AssertionError("el pie nunca tocó el suelo")


env = TerrainWrapper(level=1.0, adaptive=False)
obs, _ = env.reset(seed=0)
assert obs.shape == (348,)  # igual que Humanoid-v5: se puede continuar un modelo ya entrenado
assert mujoco.mj_id2name(env.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, 1) == "torso"

seen = {"viento": 0, "friccion": 0, "pendiente": 0, "obstaculos": 0}
for seed in range(40):
    env.reset(seed=seed)
    m = env.unwrapped.model
    assert np.isclose(np.linalg.norm(m.opt.gravity), 9.81)
    seen["viento"] += env.max_wind > 0
    seen["friccion"] += m.geom_friction[0, 0] < 1
    seen["pendiente"] += m.opt.gravity[2] > -9.81
    if env.max_height > 0:
        seen["obstaculos"] += 1
        for _ in range(6):  # recicla las cajas más allá de la primera vuelta
            env._place_next_box()
        i = 1  # plataforma de 6 m, ya movida
        height, friction = rest_height(env, m.geom_pos[1 + i, 0])
        top = m.geom_pos[1 + i, 2] + m.geom_size[1 + i, 2]
        assert abs(height - top) < 0.005, (height, top)
        assert np.isclose(friction, m.geom_friction[0, 0])
assert all(8 <= n <= 32 for n in seen.values()), seen

env = TerrainWrapper()  # adaptativo, nivel 0: igual al ambiente normal
env.reset(seed=0)
assert env.max_wind == 0 and env.max_height == 0 and env.unwrapped.model.geom_friction[0, 0] == 1
env.flat, env.level = False, 0.5
done = False
while not done:  # sin control se cae: el nivel baja
    done = env.step(np.zeros(17))[2]
assert np.isclose(env.level, 0.45)

env = HardTerrainWrapper(level=1.0, adaptive=False)
assert env.reset(seed=0)[0].shape == (348,) and env.spec.max_episode_steps == 2000
stairs = 0
for seed in range(30):
    env.reset(seed=seed)
    u, m = env.unwrapped, env.unwrapped.model
    if env.max_height == 0:
        continue
    for x in np.arange(0, 60, 0.5):  # recorre 60 m: las cajas se van reciclando
        qpos = u.init_qpos.copy()
        qpos[0] = x
        u.set_state(qpos, np.zeros(m.nv))
        env._place_next_box()
        assert env.last_end > x + 1.5, (seed, x, env.last_end)  # siempre queda terreno por delante
    boxes = [(m.geom_pos[i, 0], m.geom_size[i, 0], m.geom_pos[i, 2] + m.geom_size[i, 2]) for i in env.ground[1:]]
    center, half, top = max(boxes, key=lambda b: b[2])  # el peldaño más alto
    assert np.isclose(ground_height(m, center)[0], top)
    height, _ = rest_height(env, center)
    assert abs(height - top) < 0.005, (height, top)
    if top > env.MAX_HEIGHT:
        stairs += 1
        # de pie arriba de la escalera no es una caída; a la misma altura absoluta de un torso caído, sí
        for z, fallen in ((1.4 + top, False), (0.8 + top, True)):
            qpos[0], qpos[2] = center, z
            u.set_state(qpos, np.zeros(m.nv))
            assert env.step(np.zeros(17))[2] == fallen, (z, top)
assert stairs >= 5, stairs

env = TERRAINS["terrain_vision"]()
env.env.level = 1.0
for seed in range(20):
    obs, _ = env.reset(seed=seed)
    assert obs.shape == env.observation_space.shape == (348 + len(SCAN),)
    u, m = env.unwrapped, env.unwrapped.model
    if env.env.max_height == 0:
        assert not obs[348:].any()
        continue
    first = m.geom_pos[1, 0] - m.geom_size[1, 0]  # borde de la primera caja, a 1 m del torso
    qpos = u.init_qpos.copy()
    qpos[0] = first - 1.0
    u.set_state(qpos, np.zeros(m.nv))
    seen_heights = env.observation(np.zeros(348))[348:]
    top = m.geom_pos[1, 2] + m.geom_size[1, 2]
    assert not seen_heights[SCAN < 0.99].any() and np.isclose(seen_heights[np.isclose(SCAN, 1.1)], 10 * top)

# terrain_skills: una habilidad por episodio con su propio nivel, y todas juntas solo cuando cada una está dominada
env = TERRAINS["terrain_skills"]().env
model = env.unwrapped.model


def active():
    slope = np.degrees(np.arccos(min(1.0, -model.opt.gravity[2] / 9.81)))
    return tuple(bool(x) for x in (model.geom_friction[0, 0] < 1, env.max_wind > 0, slope > 0.01, env.max_height > 0))


for levels, together in (([0.0] * 5, False), ([0.9, 0.9, 0.9, 0.4, 0.5], False), ([0.8, 0.8, 0.8, 0.8, 0.5], True)):
    env.level, kinds = np.array(levels), []
    for seed in range(200):
        env.reset(seed=seed)
        on = active()
        assert on == (False,) * 4 if env.flat or not any(levels) else on == (True,) * 4 if env.skill == 4 \
            else on == tuple(k == env.skill for k in range(4)), (levels, env.skill, on)
        assert model.geom_friction[0, 0] >= 0.2 and env.max_wind <= 30 and env.max_height <= 0.15
        kinds.append(env.skill)
    assert (4 in kinds) == together and set(range(4)) <= set(kinds), (levels, set(kinds))
env.level = np.full(5, 0.6)
for fell, change in ((True, -0.1), (False, 0.05)):
    before, env.skill, env.flat = env.level, 1, False
    env._update_level(fell)
    assert np.allclose(env.level - before, [0, change, 0, 0, 0])
for speed, discount in ((1.5, 0.0), (4.0, 1.25 * 2.0)):  # lo que pasa de 2 m/s no se paga
    env.reset(seed=0)
    env.unwrapped.data.qvel[0] = speed
    _, reward, _, _, info = env.step(np.zeros(17))
    paid = sum(info[k] for k in ("reward_survive", "reward_forward", "reward_ctrl", "reward_contact"))
    assert np.isclose(paid - reward, max(0.0, info["reward_forward"] - 2.5)) and (paid - reward > 1) == (discount > 0)
print("ok", seen, "escaleras", stairs)
