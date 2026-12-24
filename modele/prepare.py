"""Transforme MPIIFaceGaze en un fichier .npz : image des yeux, variables du visage, position regardée.

    python prepare.py MPIIFaceGaze face_landmarker.task
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

LARG, HAUT, MARGE = 64, 32, 10  # image d'un œil, les deux coins sont à MARGE pixels des bords
REGARD = ["eyeLookUpLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
          "eyeLookUpRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight"]
# coin gauche, coin droit, paupière haute, paupière basse, iris (repères MediaPipe, côtés vus sur l'image)
YEUX = [(33, 133, 159, 145, 468), (362, 263, 386, 374, 473)]


def variables(points, formes, m):
    """Les 20 mêmes variables que variables() dans index.html. Toute modification se fait des deux côtés."""
    v = []
    for g, d, h, b, i in YEUX:
        axe = points[d] - points[g]
        larg = np.hypot(*axe)
        ux, uy = axe / larg
        dx, dy = points[i] - (points[g] + points[d]) / 2
        v += [(dx * ux + dy * uy) / larg / 0.1, (dy * ux - dx * uy) / larg / 0.1, np.hypot(*(points[h] - points[b])) / larg / 0.1]
    v += [formes[n] / 0.5 for n in REGARD]
    v += [m[0, 2] / 0.3, m[1, 2] / 0.3, m[1, 0] / 0.3, *(m[:3, 3] / 15)]
    return np.array(v, np.float32)


def image_oeil(gris, coin_g, coin_d):
    """Redresse l'œil pour que ses deux coins tombent toujours au même endroit."""
    axe = (coin_d - coin_g) / (LARG - 2 * MARGE)
    ortho = np.array([-axe[1], axe[0]])
    origine = coin_g - MARGE * axe - HAUT / 2 * ortho
    # M envoie un pixel de l'imagette vers la photo
    M = np.column_stack([axe, ortho, origine])
    return cv2.warpAffine(gris, M, (LARG, HAUT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def extraire(detecteur, bgr):
    """Renvoie (yeux, variables), ou None si le visage est absent ou les yeux fermés."""
    res = detecteur.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    if not res.face_landmarks:
        return None
    formes = {c.category_name: c.score for c in res.face_blendshapes[0]}
    if formes["eyeBlinkLeft"] > 0.65 and formes["eyeBlinkRight"] > 0.65:
        return None
    h, l = bgr.shape[:2]
    points = np.array([(p.x * l, p.y * h) for p in res.face_landmarks[0]])
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    yeux = np.stack([image_oeil(gris, points[o[0]], points[o[1]]) for o in YEUX])
    return yeux, variables(points, formes, res.facial_transformation_matrixes[0])


def creer_detecteur(modele):
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(modele)),
        output_face_blendshapes=True, output_facial_transformation_matrixes=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="dossier qui contient p00 à p14")
    ap.add_argument("modele", type=Path, help="fichier face_landmarker.task")
    ap.add_argument("--sortie", type=Path, default=Path("yeux.npz"))
    a = ap.parse_args()
    personnes = sorted(p for p in a.dataset.glob("p[0-9][0-9]") if p.is_dir())
    if not personnes:
        ap.error(f"aucun dossier p00, p01... dans {a.dataset}")

    detecteur = creer_detecteur(a.modele)
    cols = {k: [] for k in ("yeux", "variables", "cible", "distance", "personne", "session")}
    for num, dossier in enumerate(personnes):
        lignes = (dossier / f"{dossier.name}.txt").read_text().splitlines()
        gardees = 0
        for ligne in lignes:
            champs = ligne.split()
            image = cv2.imread(str(dossier / champs[0]))
            if image is None:
                raise FileNotFoundError(dossier / champs[0])
            vu = extraire(detecteur, image)
            if vu is None:
                continue
            # Colonnes 22 à 24 : centre du visage. 25 à 27 : point regardé. Repère de la caméra, en mm.
            visage, regard = np.array(champs[21:24], float), np.array(champs[24:27], float)
            cols["yeux"].append(vu[0])
            cols["variables"].append(vu[1])
            cols["cible"].append(regard[:2] / 10)
            cols["distance"].append(np.linalg.norm(regard - visage) / 10)
            cols["personne"].append(num)
            cols["session"].append(f"{dossier.name}/{Path(champs[0]).parts[0]}")
            gardees += 1
        print(f"{dossier.name} : {gardees} images gardées sur {len(lignes)}", flush=True)

    distance = np.median(cols["distance"])
    if not 25 < distance < 120:
        raise ValueError(f"distance médiane visage-écran de {distance:.0f} cm : les unités du dataset ne sont pas celles attendues (mm)")
    _, session = np.unique(cols.pop("session"), return_inverse=True)
    np.savez(a.sortie, session=session, **{k: np.asarray(v, np.uint8 if k == "yeux" else np.int64 if k == "personne" else np.float32) for k, v in cols.items()})
    print(f"{len(session)} images, distance médiane {distance:.0f} cm, écrites dans {a.sortie}")


if __name__ == "__main__":
    main()
