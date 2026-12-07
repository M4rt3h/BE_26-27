
import numpy as np


SIGNES_Q = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0])


def q_robot_vers_modele(q_robot):
    return SIGNES_Q * np.asarray(q_robot, dtype=float)


def q_modele_vers_robot(q_modele):
    return SIGNES_Q * np.asarray(q_modele, dtype=float)  # SIGNES_Q^-1 = SIGNES_Q


# Butées et vitesses max lues dans tx60l.urdf (convention q_robot)
Q_MIN = np.array([-3.14159265, -2.22529480, -2.66162711, -4.71238898, -2.13802833, -4.71238898])
Q_MAX = np.array([3.14159265, 2.22529480, 2.66162711, 4.71238898, 2.31256126, 4.71238898])
DQ_MAX = np.array([7.59218225, 6.71951762, 8.72664626, 17.36602605, 18.58775653, 25.22000769])


# ---------------------------------------------------------------------------
# III. MGD
# ---------------------------------------------------------------------------
# Paramètres de DHM (Khalil-Kleinfinger) : alpha_j, d_j, r_j  et  theta_j = q_j + DECALAGES_j
DHM = np.array([
    [0.0,        0.0,  0.375],
    [np.pi / 2,  0.0,  0.0],
    [0.0,        0.4, -0.020],
    [-np.pi / 2, 0.0,  0.450],
    [np.pi / 2,  0.0,  0.0],
    [-np.pi / 2, 0.0,  0.070],
])
DECALAGES = np.array([0.0, np.pi / 2, -np.pi / 2, 0.0, 0.0, 0.0])


def matrice_dhm(alpha, d, theta, r):
    """T_{j-1,j} = Rot(x, alpha) Trans(x, d) Rot(z, theta) Trans(z, r)."""
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, d],
                     [ca * st, ca * ct, -sa, -r * sa],
                     [sa * st, sa * ct, ca, r * ca],
                     [0, 0, 0, 1]])


def matrices_passage(q):
    """Les six matrices T_{i-1,i} (4x4) pour q en convention q_modele."""
    theta = np.asarray(q, dtype=float) + DECALAGES
    return [matrice_dhm(a, d, th, r) for (a, d, r), th in zip(DHM, theta)]


def reperes(q):
    """Liste des 7 repères T_0i (i = 0..6) exprimés dans la base."""
    T = np.eye(4)
    out = [T]
    for Ti in matrices_passage(q):
        T = T @ Ti
        out.append(T)
    return out


def mgd(q):
    """MGD : matrice 4x4 de l'outil (q en convention q_modele)."""
    return reperes(q)[-1]


def situation(q):
    """X = (x, y, z, rx, ry, rz) avec R = Rz(rz) Ry(ry) Rx(rx) (roulis, tangage, lacet)."""
    T = mgd(q)
    R = T[:3, :3]
    rx = np.arctan2(R[2, 1], R[2, 2])
    ry = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    rz = np.arctan2(R[1, 0], R[0, 0])
    return np.concatenate([T[:3, 3], [rx, ry, rz]])


# ---------------------------------------------------------------------------
# IV. MDD : jacobienne
# ---------------------------------------------------------------------------
def jacobienne(q):
    """Jacobienne géométrique 6x6 de l'OT, exprimée dans le repère de base.

    [v_e ; w_e] = J(q) @ q_dot    (q en convention q_modele)

    Toutes les articulations sont rotoïdes, d'axe z_i (3e colonne de R_0i) passant
    par l'origine o_i du repère i :
        colonne i  =  [ z_i x (o_e - o_i) ;  z_i ]
    """
    R = reperes(q)
    o_e = R[-1][:3, 3]
    J = np.zeros((6, 6))
    for i in range(1, 7):
        z_i = R[i][:3, 2]
        o_i = R[i][:3, 3]
        J[:3, i - 1] = np.cross(z_i, o_e - o_i)
        J[3:, i - 1] = z_i
    return J


def jacobienne_position(q):
    """Jacobienne analytique 3x6 de la position : X_e_dot = (x_dot, y_dot, z_dot)."""
    return jacobienne(q)[:3, :]


def mdd(q, q_dot):
    """MDD : vitesse linéaire et vitesse angulaire de l'OT (base) à partir de q_dot."""
    v = jacobienne(q) @ np.asarray(q_dot, dtype=float)
    return v[:3], v[3:]


# ---------------------------------------------------------------------------
# MDI et MGI numériques (pseudo-inverse amortie)
# ---------------------------------------------------------------------------
def _inverse_amortie(J, amortissement=1e-6):
    """J^T (J J^T + l^2 I)^-1  : inverse (ou pseudo-inverse) régularisée."""
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + amortissement ** 2 * np.eye(m))


def mdi(q, vitesse_operationnelle, amortissement=1e-6, jac=None):
    """MDI : q_dot = J^-1 @ [v_e ; w_e].

    vitesse_operationnelle : 6 valeurs (vx, vy, vz, wx, wy, wz) ou 3 valeurs
    (vx, vy, vz) -> on utilise alors la jacobienne de position (3x6), q_dot est la
    solution de norme minimale (le robot est redondant pour la position seule).
    """
    v = np.asarray(vitesse_operationnelle, dtype=float)
    jac = jac or jacobienne
    J = jac(q) if v.size == 6 else jac(q)[:3, :]
    return _inverse_amortie(J, amortissement) @ v


def erreur_pose(T, position_cible, R_cible):
    """Erreur [position ; orientation] (6,) entre la pose T et la cible."""
    e_pos = np.asarray(position_cible, dtype=float) - T[:3, 3]
    R = T[:3, :3]
    # vecteur de rotation (petit angle) qui amène R sur R_cible
    e_ori = 0.5 * sum(np.cross(R[:, k], R_cible[:, k]) for k in range(3))
    return np.concatenate([e_pos, e_ori])


def mgi(position_cible, R_cible, q_init, max_iter=200, tol=1e-9, amortissement=1e-4, jac=None):
    """MGI numérique (Newton avec la jacobienne 6x6).  q en convention q_modele.

    Retourne (q, convergence, erreur_finale).
    """
    jac = jac or jacobienne
    q = np.array(q_init, dtype=float)
    for _ in range(max_iter):
        e = erreur_pose(mgd(q), position_cible, R_cible)
        if np.linalg.norm(e) < tol:
            return q, True, np.linalg.norm(e)
        q = q + _inverse_amortie(jac(q), amortissement) @ e
    e = erreur_pose(mgd(q), position_cible, R_cible)
    return q, np.linalg.norm(e) < 1e-6, np.linalg.norm(e)


def jacobienne_pybullet(robot_id, getJacobian, end_eff_index=5):
    """Adapte la fonction getJacobian(robot_id, q, end_eff_index) (jacobiennePybullet.py,
    convention q_robot) pour qu'elle prenne q en convention q_modele : J_modele = J_robot * S.
    À passer en argument `jac` (mgi, mdi) ou `fonction_jacobienne` (generer_...)."""
    def jac(q_modele):
        q_robot = q_modele_vers_robot(q_modele)
        return np.asarray(getJacobian(robot_id, q_robot, end_eff_index)) * SIGNES_Q
    return jac


def orientation_outil(q_robot, rotation_y_deg=0.0):
    """Orientation (3x3, dans la base) de l'OT pour la configuration q_robot, puis
    tournée de rotation_y_deg degrés autour de l'axe y0 de la base.

    Pratique pour choisir l'orientation constante R_cible : on part de l'orientation
    d'une pose connue et on l'incline dans le plan de la trajectoire (plan x-z).
    """
    a = np.radians(rotation_y_deg)
    c, s = np.cos(a), np.sin(a)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return Ry @ mgd(q_robot_vers_modele(q_robot))[:3, :3]


def orientation_outil_plan(A, B):
    """Orientation constante du cahier des charges : Xe horizontal dans le plan
    vertical de la trajectoire, outil (Ze) dirigé vers le bas."""
    u = np.array([B[0] - A[0], B[1] - A[1], 0.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-9 else np.array([1.0, 0.0, 0.0])
    xe, ze = -u, np.array([0.0, 0.0, -1.0])
    return np.column_stack([xe, np.cross(ze, xe), ze])


# ---------------------------------------------------------------------------
# V.3 Génération de mouvement articulaire
# ---------------------------------------------------------------------------
def generer_trajectoire_articulaire(position, vitesse, acceleration, q0_robot,
                                    R_cible=None, verbose=True, fonction_jacobienne=None):
    """Calcule q(t), q_dot(t), q_ddot(t) à chaque instant d'échantillonnage.

    position, vitesse, acceleration : dicts 'x','y','z' renvoyés par
        trajectoire.generer_trajectoire_3d.
    q0_robot : configuration de départ (convention simulateur), proche de la
        solution voulue en A (sert d'initialisation au MGI).
    R_cible  : matrice 3x3 d'orientation constante de l'OT dans la base. Par défaut,
        l'orientation de l'OT dans la configuration q0_robot.

    Principe, à chaque instant t_k :
        q(t_k)      = MGI(X(t_k), R_cible)   (initialisé avec q(t_{k-1}))
        q_dot(t_k)  = J^-1 [X_dot(t_k) ; 0]               (MDI, orientation fixe)
        q_ddot(t_k) = J^-1 ([X_ddot ; 0] - J_dot q_dot)   (J_dot q_dot par diff. finies)

    fonction_jacobienne : jacobienne à utiliser (par défaut la vôtre) ; voir
        jacobienne_pybullet pour utiliser celle de PyBullet.

    Retourne q, q_dot, q_ddot (tableaux N x 6, convention simulateur) et un dict
    d'informations (erreurs de suivi, respect des butées, convergence).
    """
    jac = fonction_jacobienne or jacobienne
    X = np.column_stack([position['x'], position['y'], position['z']])
    V = np.column_stack([vitesse['x'], vitesse['y'], vitesse['z']])
    A = np.column_stack([acceleration['x'], acceleration['y'], acceleration['z']])
    N = len(X)

    q = q_robot_vers_modele(q0_robot)
    if R_cible is None:
        R_cible = mgd(q)[:3, :3]
    R_cible = np.asarray(R_cible, dtype=float)

    # Si q0 est loin de A, un seul MGI peut diverger : on rejoint X(0) en 40 petits
    # pas rectilignes (avec la même orientation) en partant de la pose de q0.
    X_depart = mgd(q)[:3, 3]
    for a in np.linspace(0.0, 1.0, 41)[1:]:
        q, _, _ = mgi(X_depart + a * (X[0] - X_depart), R_cible, q, jac=jac)

    Q = np.zeros((N, 6))
    dQ = np.zeros((N, 6))
    ddQ = np.zeros((N, 6))
    echecs = 0
    h = 1e-6
    for k in range(N):
        q, ok, _ = mgi(X[k], R_cible, q, jac=jac)
        echecs += (not ok)
        J = jac(q)
        Jinv = _inverse_amortie(J)
        dq = Jinv @ np.concatenate([V[k], np.zeros(3)])
        # J_dot q_dot  ~  (J(q + h q_dot) - J(q)) q_dot / h
        Jdot_dq = (jac(q + h * dq) - J) @ dq / h
        ddq = Jinv @ (np.concatenate([A[k], np.zeros(3)]) - Jdot_dq)
        Q[k], dQ[k], ddQ[k] = q, dq, ddq

    # conversion vers la convention du simulateur
    Q_r, dQ_r, ddQ_r = Q * SIGNES_Q, dQ * SIGNES_Q, ddQ * SIGNES_Q

    erreur = np.array([np.linalg.norm(mgd(Q[k])[:3, 3] - X[k]) for k in range(N)])
    info = {
        'echecs_mgi': echecs,
        'erreur_position_max': erreur.max(),
        'hors_butees': np.any((Q_r < Q_MIN) | (Q_r > Q_MAX), axis=0),
        'vitesse_trop_grande': np.any(np.abs(dQ_r) > DQ_MAX, axis=0),
    }
    if verbose:
        print(f"MGI non convergé : {echecs}/{N} instants ; erreur de position max = "
              f"{erreur.max():.2e} m")
        if info['hors_butees'].any():
            print("ATTENTION butées dépassées pour les articulations :",
                  list(np.where(info['hors_butees'])[0] + 1))
        if info['vitesse_trop_grande'].any():
            print("ATTENTION vitesse max dépassée pour les articulations :",
                  list(np.where(info['vitesse_trop_grande'])[0] + 1))
    return Q_r, dQ_r, ddQ_r, info


def afficher_profils_articulaires(temps, q, dq, ddq=None):
    """Courbes q(t), q_dot(t) (et q_ddot(t) si fourni) pour les 6 articulations."""
    import matplotlib.pyplot as plt
    n = 3 if ddq is not None else 2
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), sharex=True)
    donnees = [(q, "q (rad)"), (dq, "q̇ (rad/s)")]
    if ddq is not None:
        donnees.append((ddq, "q̈ (rad/s²)"))
    for ax, (d, nom) in zip(axes, donnees):
        for j in range(6):
            ax.plot(temps, d[:, j], label=f"q{j + 1}")
        ax.set_ylabel(nom)
        ax.grid(True)
    axes[0].legend(ncol=6, loc="best")
    axes[-1].set_xlabel("temps (s)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# VI. Simulation de la trajectoire dans PyBullet
# ---------------------------------------------------------------------------
def simuler_trajectoire(robot_id, joints, q, dq, Te, end_eff_index=5, temps_reel=True):
    """Envoie q(t_k), q_dot(t_k) au robot toutes les Te secondes (contrôle en position).

    q, dq : tableaux N x 6 (convention simulateur) renvoyés par
            generer_trajectoire_articulaire.
    Te    : période d'échantillonnage (doit être un multiple du pas du simulateur dt).
    Le robot est d'abord replacé en q[0]. Retourne la position et la vitesse
    réellement atteintes par l'OT (N x 3 chacune) pour comparer avec X(t), Xd(t).
    """
    import time
    import pybullet as p
    dt = p.getPhysicsEngineParameters()['fixedTimeStep']
    pas = max(1, int(round(Te / dt)))
    p.setRealTimeSimulation(0)               # on pilote nous-mêmes les pas
    for j, qj, dqj in zip(joints, q[0], dq[0]):
        p.resetJointState(robot_id, j, qj, dqj)
    X_reel = np.zeros((len(q), 3))
    Xd_reel = np.zeros((len(q), 3))
    for k in range(len(q)):
        p.setJointMotorControlArray(robot_id, joints, p.POSITION_CONTROL,
                                    targetPositions=q[k], targetVelocities=dq[k])
        for _ in range(pas):
            p.stepSimulation()
        X_reel[k] = p.getLinkState(robot_id, end_eff_index, computeForwardKinematics=True)[4]
        etats = p.getJointStates(robot_id, joints)
        q_r = np.array([e[0] for e in etats])
        dq_r = np.array([e[1] for e in etats])
        Xd_reel[k] = jacobienne_position(q_robot_vers_modele(q_r)) @ q_robot_vers_modele(dq_r)
        if temps_reel:
            time.sleep(Te)
    return X_reel, Xd_reel


def dessiner_trajectoire(X, couleur=(0, 0, 1), pas=5):
    """Trace la consigne X(t) dans la fenêtre PyBullet."""
    import pybullet as p
    idx = list(range(0, len(X), pas)) + [len(X) - 1]
    for a, b in zip(idx[:-1], idx[1:]):
        p.addUserDebugLine(X[a], X[b], couleur, lineWidth=2)


def tracer_erreurs(temps, X, Xd, X_reel, Xd_reel):
    """Erreurs consigne - robot simulé sur X(t) (mm) et Xd(t) (mm/s), axe par axe."""
    import matplotlib.pyplot as plt
    eX = (X - X_reel) * 1e3
    eV = (Xd - Xd_reel) * 1e3
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for i, nom in enumerate("xyz"):
        axes[i, 0].plot(temps, eX[:, i])
        axes[i, 0].set_ylabel(f"e_{nom} (mm)")
        axes[i, 1].plot(temps, eV[:, i], color="tab:orange")
        axes[i, 1].set_ylabel(f"e_{nom}' (mm/s)")
    axes[0, 0].set_title(f"Erreur sur X(t) - max ‖e‖ = {np.linalg.norm(eX, axis=1).max():.2f} mm")
    axes[0, 1].set_title(f"Erreur sur Ẋ(t) - max ‖e‖ = {np.linalg.norm(eV, axis=1).max():.2f} mm/s")
    for ax in axes.flat:
        ax.grid(True)
    for ax in axes[-1]:
        ax.set_xlabel("temps (s)")
    fig.tight_layout()
    return fig
