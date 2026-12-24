# Sakkad

Suivi du regard à la webcam, dans le navigateur. Open source.

L'objectif est un **défi de regard** pour l'esport : tout le monde regarde le même clip, puis chacun voit ce qu'il a raté.

## État du projet

Étape actuelle : test de faisabilité. La page calibre le regard sur 9 points, puis le vérifie sur 18 cibles.

- [x] Page de test et score de référence (régression ridge sur les repères du visage)
- [ ] Mesures sur de vraies personnes, tête stable puis en mouvement
- [ ] CNN entraîné sur l'image des yeux, comparé au score de référence ([code prêt](modele/), entraînement à lancer)
- [ ] Défi de regard sur un clip

La page n'a été vérifiée pour l'instant que sur un regard simulé, donc aucun chiffre de précision n'est annoncé ici.

## Lancer

Il faut une webcam et une connexion Internet (MediaPipe et son modèle sont téléchargés au démarrage).

```sh
python -m http.server 8000
```

Puis ouvrir http://localhost:8000 dans Chrome.

## Comment ça marche

1. MediaPipe Face Landmarker repère le visage, les iris et l'orientation de la tête.
2. Ces repères deviennent 20 variables.
3. Une régression ridge, ajustée sur les 9 points de calibration, les convertit en position sur l'écran.
4. Le test compte les bonnes zones sur une grille 3 x 3 et mesure l'erreur en centimètres.

## Vie privée

Les images de la webcam ne quittent pas le navigateur. La politique de sécurité de la page bloque aussi les statistiques d'usage que MediaPipe envoie à Google.

## Licence

MIT
