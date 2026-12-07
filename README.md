# BE – Génération de trajectoires avec le TX60l

## Installation

PyBullet n'a pas de binaire Windows sur PyPI : utiliser conda (ou installer les Microsoft C++ Build Tools).

```
conda create -n be python=3.11 -y
conda activate be
conda install -c conda-forge pybullet jupyter numpy matplotlib -y
```

## Utilisation

**Trajectoire opérationnelle seule (sans PyBullet)** : modifier les entrées en bas de `trajectoire.py`, puis

```
python trajectoire.py
```

**Chaîne complète** : ouvrir `introEtudiant_pybulletTX60l.ipynb` et exécuter les cellules dans l'ordre.

| Section du notebook | Contenu |
|---|---|
| Début | Lancement de PyBullet, chargement du robot |
| Trajectoire opérationnelle | Entrées `A, B, VA, VB, KA, KB, T, Te`, appel à `traj`, courbes x/z (avec temps de commutation), vitesse de l'outil, trajectoire 3D |
| Validation des modèles | MGD et Jacobienne comparés à PyBullet (précision, temps CPU), tests MDD/MDI et MGI |
| Trajectoire articulaire | q(t), q̇(t), q̈(t) (une couleur par liaison), vérification des butées et vitesses max |
| Simulation PyBullet | Robot de A à B, erreurs sur X(t) et Ẋ(t) entre consigne et robot simulé |

## Fichiers

| Fichier | Rôle |
|---|---|
| `trajectoire.py` | `traj(A, B, VA, VB, KA, KB, T, Te)` : polynôme de degré 5 par axe, X, Ẋ, Ẍ, temps de commutation, affichages |
| `modele_tx60l.py` | MGD (DHM) et situation (position + angles d'Euler), Jacobienne, MDD/MDI, MGI, trajectoire articulaire, simulation, courbes d'erreur |
| `validation.py` | Tests des modèles et comparaison avec PyBullet |

## Modélisation

Paramètres de DHM (Khalil-Kleinfinger), `T(j-1, j) = Rot(x, α) Trans(x, d) Rot(z, θ) Trans(z, r)` :

| j | α | d (m) | θ | r (m) |
|---|---|---|---|---|
| 1 | 0 | 0 | θ1 | 0.375 |
| 2 | π/2 | 0 | θ2 | 0 |
| 3 | 0 | 0.400 | θ3 | −0.020 |
| 4 | −π/2 | 0 | θ4 | 0.450 |
| 5 | π/2 | 0 | θ5 | 0 |
| 6 | −π/2 | 0 | θ6 | 0.070 |

Correspondance angles modèle ↔ angles robot (PyBullet) : `θj = Sj · qj + θj0` avec

- `S = (1, −1, −1, 1, −1, 1)` (sens des axes dans l'URDF),
- `θ0 = (0, π/2, −π/2, 0, 0, 0)`.

Le repère outil correspond au repère du lien 5 (`link_6`) de PyBullet, confondu avec `tool0`.

## Choix

- **Trajectoire** : un polynôme de degré 5 par axe (6 conditions : position, vitesse, accélération en A et B). Les temps de commutation affichés sont les instants où ẍ = 0 (accélération → décélération) et où ẋ = 0 (changement de sens).
- **Orientation** : constante, Xe horizontal dans le plan vertical de la trajectoire, outil vers le bas (`orientation_outil_plan`).
- **q(t)** : MGI de Newton à chaque instant (initialisé avec q à l'instant précédent), q̇ = J⁻¹ [Ẋ ; 0], q̈ = J⁻¹ ([Ẍ ; 0] − J̇ q̇).
- **Vitesse réelle de l'outil** en simulation : Ẋ = J(q) q̇ avec les q et q̇ mesurés dans PyBullet.
