import warnings

import numpy as np
import matplotlib.pyplot as plt

P = np.polynomial.polynomial
AXES = "xyz"


def coeffs_poly5(xA, VA, KA, xB, VB, KB, T):
    d = xB - xA
    a3 = (20 * d - (8 * VB + 12 * VA) * T - (3 * KA - KB) * T**2) / (2 * T**3)
    a4 = (-30 * d + (14 * VB + 16 * VA) * T + (3 * KA - 2 * KB) * T**2) / (2 * T**4)
    a5 = (12 * d - 6 * (VB + VA) * T + (KB - KA) * T**2) / (2 * T**5)
    return np.array([xA, VA, KA / 2, a3, a4, a5])


def verifier_entrees(A, B, VA, VB, KA, KB, T, Te):
    if T <= 0 or Te <= 0 or Te > T:
        raise ValueError("Il faut 0 < Te <= T")
    if not 1e-3 <= Te <= 10e-3:
        warnings.warn(f"Te = {Te * 1e3:g} ms : le sujet demande Te entre 1 et 10 ms")
    if not 1.0 <= T <= 3.0:
        warnings.warn(f"T = {T:g} s : T attendu entre 1 et 3 s")
    if abs(round(T / Te) * Te - T) > 1e-9:
        warnings.warn("T n'est pas un multiple de Te")

    # plan vertical : composantes horizontales colinéaires
    horiz = [v[:2] for v in (B - A, VA, VB, KA, KB)]
    ref = next((h for h in horiz if np.linalg.norm(h) > 1e-12), None)
    if ref is not None:
        u = ref / np.linalg.norm(ref)
        if any(abs(u[0] * h[1] - u[1] * h[0]) > 1e-9 for h in horiz):
            warnings.warn("La trajectoire ne reste pas dans un plan vertical")


def traj(A, B, VA, VB, KA, KB, T, Te):
    A, B, VA, VB, KA, KB = (np.asarray(v, dtype=float) for v in (A, B, VA, VB, KA, KB))
    verifier_entrees(A, B, VA, VB, KA, KB, T, Te)

    t = np.linspace(0.0, T, int(round(T / Te)) + 1)
    C = np.array([coeffs_poly5(A[i], VA[i], KA[i], B[i], VB[i], KB[i], T) for i in range(3)])

    X = np.column_stack([P.polyval(t, c) for c in C])
    Xd = np.column_stack([P.polyval(t, P.polyder(c, 1)) for c in C])
    Xdd = np.column_stack([P.polyval(t, P.polyder(c, 2)) for c in C])
    return t, X, Xd, Xdd, C


def racines_dans(c, T, tol=1e-12):
    c = P.polytrim(np.asarray(c, dtype=float), tol)
    if len(c) < 2:
        return []
    racines = []
    for r in P.polyroots(c):
        if abs(r.imag) < 1e-9 and 1e-9 < r.real < T - 1e-9:
            e = 1e-6 * T
            if P.polyval(r.real - e, c) * P.polyval(r.real + e, c) < 0:
                racines.append(float(r.real))
    return sorted({round(r, 9) for r in racines})


def temps_commutation(c, T):
    return {
        "acc_nulle": racines_dans(P.polyder(c, 2), T),
        "vit_nulle": racines_dans(P.polyder(c, 1), T),
    }


def vitesse_outil(Xd, Xdd):
    return np.linalg.norm(Xd, axis=1), np.linalg.norm(Xdd, axis=1)


def vers_dicts(M):
    return {nom: M[:, i] for i, nom in enumerate(AXES)}


def tracer_axe(t, X, Xd, Xdd, C, axe="x"):
    i = AXES.index(axe)
    T = t[-1]
    tc = temps_commutation(C[i], T)

    fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    courbes = [(X, f"{axe}(t) (m)"), (Xd, f"{axe}'(t) (m/s)"), (Xdd, f"{axe}''(t) (m/s²)")]
    for ax, (M, nom) in zip(axs, courbes):
        ax.plot(t, M[:, i], lw=2)
        for tk in tc["acc_nulle"]:
            ax.axvline(tk, color="tab:red", ls="--",
                       label=f"{axe}''=0 : t = {tk:.3f} s" if ax is axs[0] else None)
        for tk in tc["vit_nulle"]:
            ax.axvline(tk, color="tab:gray", ls=":",
                       label=f"{axe}'=0 : t = {tk:.3f} s" if ax is axs[0] else None)
        ax.set_ylabel(nom)
        ax.grid(True)
    if tc["acc_nulle"] or tc["vit_nulle"]:
        axs[0].legend(loc="best", fontsize=8)
    axs[0].set_title(f"Axe {axe} - temps de commutation : "
                     f"{', '.join(f'{v:.3f}' for v in tc['acc_nulle'] + tc['vit_nulle']) or 'aucun'} s")
    axs[-1].set_xlabel("t (s)")
    fig.tight_layout()
    return fig


def tracer_vitesse_outil(t, Xd, Xdd):
    v, a = vitesse_outil(Xd, Xdd)
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axs[0].plot(t, v, lw=2, color="tab:purple")
    k = np.argmax(v)
    axs[0].plot(t[k], v[k], "o", color="tab:purple")
    axs[0].annotate(f"max {v[k]:.3f} m/s à t = {t[k]:.3f} s", (t[k], v[k]),
                    textcoords="offset points", xytext=(5, -15))
    axs[0].set_ylabel("‖Ẋ‖ (m/s)")
    axs[0].set_title("Vitesse et accélération de l'outil")
    axs[1].plot(t, a, lw=2, color="tab:orange")
    axs[1].set_ylabel("‖Ẍ‖ (m/s²)")
    axs[1].set_xlabel("t (s)")
    for ax in axs:
        ax.grid(True)
    fig.tight_layout()
    return fig


def tracer_3d(X, Xd=None):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(X[:, 0], X[:, 1], X[:, 2], lw=2, label="X(t)")
    ax.scatter(*X[0], color="green", s=80, label="A")
    ax.scatter(*X[-1], color="red", s=80, label="B")

    centre = (X.max(axis=0) + X.min(axis=0)) / 2
    r = max(np.ptp(X, axis=0).max(), 1e-3) / 2 * 1.1
    if Xd is not None:
        for k, coul in ((0, "green"), (-1, "red")):
            if np.linalg.norm(Xd[k]) > 1e-12:
                ax.quiver(*X[k], *Xd[k], length=0.4 * r, normalize=True, color=coul)
    ax.set_xlim(centre[0] - r, centre[0] + r)
    ax.set_ylim(centre[1] - r, centre[1] + r)
    ax.set_zlim(centre[2] - r, centre[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("Trajectoire opérationnelle X(t)")
    ax.legend()
    return fig


def afficher_tout(t, X, Xd, Xdd, C, axes="xz", show=True):
    figs = [tracer_axe(t, X, Xd, Xdd, C, a) for a in axes]
    figs += [tracer_vitesse_outil(t, Xd, Xdd), tracer_3d(X, Xd)]
    if show:
        plt.show()
    return figs


if __name__ == "__main__":
    A = [0.30, 0.02, 0.90]
    B = [0.90, 0.02, 0.10]
    VA = [0.0, 0.0, 0.0]
    VB = [0.25, 0.0, 0.0]
    KA = [0.0, 0.0, 0.0]
    KB = [0.0, 0.0, 0.0]
    T = 2.0
    Te = 0.01

    t, X, Xd, Xdd, C = traj(A, B, VA, VB, KA, KB, T, Te)
    for i, a in enumerate(AXES):
        print(f"{a}(t) : coefficients a0..a5 = {np.round(C[i], 5)}")
        print(f"       temps de commutation : {temps_commutation(C[i], T)}")
    afficher_tout(t, X, Xd, Xdd, C)
