import time

import numpy as np

from modele_tx60l import (Q_MIN, Q_MAX, SIGNES_Q, jacobienne, mdd, mdi, mgd, mgi,
                          q_robot_vers_modele)


def _configs(N, graine):
    return np.random.default_rng(graine).uniform(0.9 * Q_MIN, 0.9 * Q_MAX, size=(N, 6))


def _placer(robot, joints, q):
    import pybullet as p
    for j, qj in zip(joints, q):
        p.resetJointState(robot, j, qj)


def tests_mgd():
    """Configurations remarquables (q en convention robot)."""
    cas = {
        "q = 0":      (np.zeros(6), [0.0, 0.02, 1.295]),
        "q2 = pi/2":  (np.array([0, np.pi / 2, 0, 0, 0, 0]), [0.92, 0.02, 0.375]),
        "q3 = pi/2":  (np.array([0, 0, np.pi / 2, 0, 0, 0]), [0.52, 0.02, 0.775]),
        "q5 = pi/2":  (np.array([0, 0, 0, 0, np.pi / 2, 0]), [0.07, 0.02, 1.225]),
    }
    print("=== MGD : configurations remarquables ===")
    for nom, (q, attendu) in cas.items():
        pos = mgd(q_robot_vers_modele(q))[:3, 3]
        print(f"{nom:10s} attendu {attendu}  obtenu {np.round(pos, 4)}  "
              f"err {np.linalg.norm(pos - attendu):.1e} m")


def valider_mgd(robot, joints, lien=5, N=1000, graine=0):
    """MGD analytique vs PyBullet : précision et temps CPU."""
    import pybullet as p
    p.setRealTimeSimulation(0)
    Q = _configs(N, graine)

    t0 = time.perf_counter()
    T_mod = [mgd(q_robot_vers_modele(q)) for q in Q]
    t_mod = (time.perf_counter() - t0) / N

    err_pos, err_rot = [], []
    t0 = time.perf_counter()
    for q, T in zip(Q, T_mod):
        _placer(robot, joints, q)
        st = p.getLinkState(robot, lien, computeForwardKinematics=True)
        R_sim = np.array(p.getMatrixFromQuaternion(st[5])).reshape(3, 3)
        err_pos.append(np.linalg.norm(T[:3, 3] - st[4]))
        err_rot.append(np.linalg.norm(T[:3, :3] - R_sim))
    t_sim = (time.perf_counter() - t0) / N

    print(f"=== MGD vs PyBullet ({N} configurations) ===")
    print(f"Erreur position max : {max(err_pos):.2e} m   moyenne : {np.mean(err_pos):.2e} m")
    print(f"Erreur rotation max : {max(err_rot):.2e}     moyenne : {np.mean(err_rot):.2e}")
    print(f"Temps CPU : modèle {t_mod * 1e6:.1f} µs   PyBullet {t_sim * 1e6:.1f} µs")
    return max(err_pos), max(err_rot)


def valider_jacobienne(robot, joints, lien=5, N=1000, graine=0):
    """Jacobienne analytique vs PyBullet (point = origine du repère du lien)."""
    import pybullet as p
    p.setRealTimeSimulation(0)
    Q = _configs(N, graine)
    zeros = [0.0] * 6

    t0 = time.perf_counter()
    J_mod = [jacobienne(q_robot_vers_modele(q)) * SIGNES_Q for q in Q]
    t_mod = (time.perf_counter() - t0) / N

    err = []
    t0 = time.perf_counter()
    for q, J in zip(Q, J_mod):
        _placer(robot, joints, q)
        jt, jr = p.calculateJacobian(robot, lien, [0.0, 0.0, 0.0], list(q), zeros, zeros)
        err.append(np.linalg.norm(J - np.vstack([jt, jr])))
    t_sim = (time.perf_counter() - t0) / N

    print(f"=== Jacobienne vs PyBullet ({N} configurations) ===")
    print(f"Erreur max : {max(err):.2e}   moyenne : {np.mean(err):.2e}")
    print(f"Temps CPU : modèle {t_mod * 1e6:.1f} µs   PyBullet {t_sim * 1e6:.1f} µs")
    return max(err)


def tests_mdd_mdi(N=200, graine=0):
    """Cohérence MDD / MDI et dérivée numérique du MGD."""
    rng = np.random.default_rng(graine)
    Q = _configs(N, graine)
    err_aller_retour, err_derivee = [], []
    for q in Q:
        qm = q_robot_vers_modele(q)
        dq = rng.uniform(-1, 1, 6)
        v, w = mdd(qm, dq)
        err_aller_retour.append(np.linalg.norm(mdi(qm, np.concatenate([v, w]), 0.0) - dq))
        h = 1e-7
        v_num = (mgd(qm + h * dq)[:3, 3] - mgd(qm - h * dq)[:3, 3]) / (2 * h)
        err_derivee.append(np.linalg.norm(v - v_num))

    print(f"=== MDD / MDI ({N} configurations) ===")
    print(f"MDI(MDD(q')) - q' max          : {max(err_aller_retour):.2e} rad/s")
    print(f"J q' - d(MGD)/dt max           : {max(err_derivee):.2e} m/s")
    print(f"det J en q = 0 (singularité)   : {np.linalg.det(jacobienne(np.zeros(6))):.1e}")
    return max(err_aller_retour), max(err_derivee)


def tests_mgi(N=200, graine=0):
    """MGD(MGI(X)) = X en partant d'une configuration voisine."""
    rng = np.random.default_rng(graine)
    Q = _configs(N, graine)
    err, echecs = [], 0
    t0 = time.perf_counter()
    for q in Q:
        T = mgd(q_robot_vers_modele(q))
        q_init = q_robot_vers_modele(q + rng.uniform(-0.1, 0.1, 6))
        q_sol, ok, _ = mgi(T[:3, 3], T[:3, :3], q_init)
        echecs += not ok
        err.append(np.linalg.norm(mgd(q_sol)[:3, 3] - T[:3, 3]))
    t_mgi = (time.perf_counter() - t0) / N

    print(f"=== MGI ({N} configurations) ===")
    print(f"Non convergés : {echecs}/{N}   erreur position max : {max(err):.2e} m")
    print(f"Temps CPU moyen : {t_mgi * 1e3:.2f} ms")
    return echecs, max(err)
