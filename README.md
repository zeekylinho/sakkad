# Sakkad

Naviguer sur Internet sans les mains, avec une simple webcam. Open source.

La tête déplace le curseur, le visage clique. L'objectif du projet est de **ne plus cliquer sans le vouloir** : un petit réseau de neurones, entraîné de zéro, doit séparer un geste voulu d'un visage qui parle, rit ou bâille.

| Action | Geste |
|---|---|
| Bouger le curseur | Tourner la tête |
| Clic gauche | Lever les sourcils |
| Clic droit | Ouvrir la bouche une demi-seconde |
| Défiler | Amener le curseur en haut ou en bas de l'écran |
| Pause, reprise | Fermer les yeux une seconde |

## État du projet

- [x] Page de navigation, avec des gestes reconnus par de simples seuils (le score à battre)
- [x] Outil pour enregistrer des gestes
- [ ] Collecte auprès d'une quinzaine de volontaires
- [ ] Modèle entraîné, comparé aux seuils sur des personnes jamais vues
- [ ] Essais avec des personnes concernées
- [ ] Extension de navigateur, pour tous les sites

La page n'a été vérifiée pour l'instant qu'avec un visage simulé. Aucun chiffre de fiabilité n'est donc annoncé ici.

## Lancer

Il faut une webcam et une connexion Internet (MediaPipe et son modèle sont téléchargés au démarrage).

```sh
python -m http.server 8000
```

- Naviguer : http://localhost:8000
- Enregistrer ses gestes : http://localhost:8000/enregistrer.html

Ouvrir les fichiers par un double-clic ne marche pas, le navigateur bloque alors les scripts.

## Les fichiers

- `visage.js` : webcam et repères du visage, avec MediaPipe.
- `gestes.js` : reconnaissance des gestes par seuils. Le modèle prendra sa place.
- `index.html` : calibration et navigation.
- `enregistrer.html` : enregistrement d'une séance d'environ cinq minutes, 10 fois chaque geste puis 2 min 30 de visage naturel.

## Format d'un enregistrement

Un fichier JSON d'environ 7 Mo. Chaque extrait a une étiquette (`gauche`, `droit`, `pause` ou `rien/...`) et une liste d'images `[temps en ms, valeurs]`. Les valeurs sont, dans l'ordre :

1. les 52 expressions listées dans `expressions` ;
2. 9 nombres de pose : l'axe avant de la tête, son axe latéral, puis sa position en cm ;
3. les coordonnées x, y, z des points MediaPipe listés dans `points`.

`null` remplace les valeurs quand le visage est perdu.

## Vie privée

Les images de la webcam ne quittent pas le navigateur, et la politique de sécurité des pages bloque les statistiques d'usage que MediaPipe envoie à Google. Un enregistrement ne contient ni image, ni son, ni nom, mais il décrit un visage : il ne doit pas être publié ni ajouté à ce dépôt. Chaque fichier porte un code qui permet de demander son effacement.

## Inspirations

[Project Gameface](https://github.com/google/project-gameface), la souris pilotée par le visage de Google (dépôt archivé).

## Licence

MIT
