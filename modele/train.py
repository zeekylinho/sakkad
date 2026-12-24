"""Entraîne le CNN et le compare à la régression de la page de test, sur des personnes jamais vues.

    python train.py yeux.npz

Le réseau apprend à être calibré : à chaque étape il reçoit 9 images d'une session, une régression
ridge s'ajuste dessus, et l'erreur est mesurée sur d'autres images de la même session.
"""
import argparse

import numpy as np
import torch
from torch import nn

SUPPORT, REQUETES = 9, 24
SESSIONS_PAR_ETAPE = 8
TIRAGES = 100  # calibrations simulées par personne pour l'évaluation
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # les mêmes que dans index.html


class Sakkad(nn.Module):
    def __init__(self, n_variables, dim=32):
        super().__init__()
        def bloc(e, s):
            return [nn.Conv2d(e, s, 3, padding=1), nn.GroupNorm(8, s), nn.ReLU(), nn.MaxPool2d(2)]
        self.cnn = nn.Sequential(*bloc(2, 32), *bloc(32, 64), *bloc(64, 64), nn.Flatten(), nn.Linear(64 * 4 * 8, 64), nn.ReLU())
        self.tete = nn.Sequential(nn.Linear(64 + n_variables, 64), nn.ReLU(), nn.Linear(64, dim))
        self.log_lambda = nn.Parameter(torch.tensor(-3.0))

    def forward(self, yeux, variables):
        x = yeux.float()
        # Contraste ramené à la même échelle pour chaque œil : la lumière compte moins.
        x = (x - x.mean((-2, -1), keepdim=True)) / (x.std((-2, -1), keepdim=True) + 8)
        return self.tete(torch.cat([self.cnn(x), variables], 1))


def ridge(xs, ys, xq, lam):
    """Calibration : ajuste sur (xs, ys), prédit pour xq. Dimensions : lot, images, variables."""
    mx, my = xs.mean(1, keepdim=True), ys.mean(1, keepdim=True)
    xs, n = xs - mx, xs.shape[1]
    noyau = xs @ xs.mT + lam * n * torch.eye(n, device=xs.device)
    return (xq - mx) @ xs.mT @ torch.linalg.solve(noyau, ys - my) + my


def ridge_reference(xs, ys, xq):
    """Celle d'index.html : lambda choisi en cachant un point de calibration à la fois."""
    n = xs.shape[1]
    erreurs = []
    for lam in LAMBDAS:
        e = []
        for i in range(n):
            autres = [j for j in range(n) if j != i]
            e.append((ridge(xs[:, autres], ys[:, autres], xs[:, i:i + 1], lam) - ys[:, i:i + 1]).norm(dim=-1))
        erreurs.append(torch.cat(e, 1).median(1).values)
    choix = torch.stack(erreurs).argmin(0)
    toutes = torch.stack([ridge(xs, ys, xq, lam) for lam in LAMBDAS])
    return toutes[choix, torch.arange(len(xs), device=xs.device)]


def sessions_de(d, personnes):
    """Indices des images de chaque session assez longue, rangés par personne."""
    besoin = SUPPORT + REQUETES
    parp = {}
    for p in personnes:
        ids = (d["personne"] == p).nonzero()[:, 0]
        groupes = [ids[d["session"][ids] == s] for s in d["session"][ids].unique()]
        parp[int(p)] = [g for g in groupes if len(g) >= besoin]
        if not parp[int(p)]:
            raise ValueError(f"personne {int(p)} : aucune session d'au moins {besoin} images")
    return parp


def tirer(parp, personnes, gen):
    lots = []
    for p in personnes:
        g = parp[p][torch.randint(len(parp[p]), (1,), generator=gen).item()]
        lots.append(g[torch.randperm(len(g), generator=gen)[:SUPPORT + REQUETES].to(g.device)])
    return torch.stack(lots)


def predire(modele, d, idx):
    f = modele(d["yeux"][idx.flatten()], d["variables"][idx.flatten()]).view(*idx.shape, -1)
    return ridge(f[:, :SUPPORT], d["cible"][idx[:, :SUPPORT]], f[:, SUPPORT:], modele.log_lambda.exp())


def entrainer(d, personnes, etapes, gen):
    modele = Sakkad(d["variables"].shape[1]).to(d["cible"].device)
    opt = torch.optim.AdamW(modele.parameters(), lr=1e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=etapes)
    parp, noms = sessions_de(d, personnes), [int(p) for p in personnes]
    for etape in range(etapes):
        idx = tirer(parp, [noms[i] for i in torch.randint(len(noms), (SESSIONS_PAR_ETAPE,), generator=gen)], gen)
        perte = (predire(modele, d, idx) - d["cible"][idx[:, SUPPORT:]]).norm(dim=-1).mean()
        opt.zero_grad()
        perte.backward()
        nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
        plan.step()
        if (etape + 1) % 500 == 0:
            print(f"  étape {etape + 1}/{etapes}, erreur d'entraînement {perte.item():.2f} cm", flush=True)
    return modele


@torch.no_grad()
def evaluer(modele, d, personnes, gen):
    """Par personne : erreur en cm et en degrés. Les trois méthodes voient les mêmes tirages."""
    modele.eval()
    res = {}
    for p, sessions in sessions_de(d, personnes).items():
        idx = torch.cat([tirer({p: sessions}, [p], gen) for _ in range(TIRAGES)])
        s, q = idx[:, :SUPPORT], idx[:, SUPPORT:]
        cible = d["cible"][q]
        sorties = {
            "centre": d["cible"][s].mean(1, keepdim=True).expand_as(cible),  # ignore les yeux
            "régression": ridge_reference(d["variables"][s], d["cible"][s], d["variables"][q]),
            "CNN": predire(modele, d, idx),
        }
        res[p] = {}
        for nom, vu in sorties.items():
            cm = (vu - cible).norm(dim=-1)
            res[p][nom] = (cm.mean().item(), torch.rad2deg(torch.atan(cm / d["distance"][q])).mean().item())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("donnees", help="fichier créé par prepare.py")
    ap.add_argument("--etapes", type=int, default=6000)
    ap.add_argument("--groupes", type=int, default=5, help="nombre de groupes de personnes pour la validation croisée")
    ap.add_argument("--sortie", default="sakkad.pt")
    a = ap.parse_args()

    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    d = {k: torch.from_numpy(v).to(appareil) for k, v in np.load(a.donnees).items()}
    personnes = d["personne"].unique().cpu()
    if not 2 <= a.groupes <= len(personnes):
        ap.error(f"--groupes doit être entre 2 et {len(personnes)}")
    print(f"{len(d['cible'])} images, {len(personnes)} personnes, sur {appareil}")

    res = {}
    for g in range(a.groupes):
        test = personnes[g::a.groupes]
        apprentissage = personnes[~torch.isin(personnes, test)]
        print(f"Groupe {g + 1}/{a.groupes}, test sur {test.tolist()}")
        res |= evaluer(entrainer(d, apprentissage, a.etapes, gen), d, test, gen)

    noms = ["centre", "régression", "CNN"]
    print("\nErreur moyenne après 9 images de calibration, personnes jamais vues")
    print(f"{'personne':>9}" + "".join(f"{n:>20}" for n in noms))
    for p in sorted(res):
        print(f"{p:>9}" + "".join(f"{res[p][n][0]:>11.2f} cm {res[p][n][1]:>4.1f}°" for n in noms))
    print(f"{'moyenne':>9}" + "".join("{:>11.2f} cm {:>4.1f}°".format(*np.mean([r[n] for r in res.values()], 0)) for n in noms))
    gagnees = sum(r["CNN"][0] < r["régression"][0] for r in res.values())
    print(f"Le CNN bat la régression pour {gagnees} personnes sur {len(res)}.")

    print("\nModèle final, entraîné sur tout le monde")
    torch.save(entrainer(d, personnes, a.etapes, gen).state_dict(), a.sortie)
    print(f"Écrit dans {a.sortie}")


if __name__ == "__main__":
    main()
