# Le modèle

Un petit CNN qui regarde directement l'image des yeux, et qui doit battre la régression de la page de test.

## L'idée

La page résume le visage en 20 nombres, puis ajuste une régression sur la calibration. Le CNN garde ce principe, mais il apprend lui-même ce qu'il faut retenir de l'œil.

1. Les deux yeux sont redressés et découpés en images de 64 x 32 pixels.
2. Le CNN les combine avec les 20 variables du visage, dont l'orientation de la tête, et produit 32 nombres.
3. Une régression ridge convertit ces 32 nombres en position regardée, après 9 images de calibration.

L'entraînement reproduit cette calibration à chaque étape : 9 images pour ajuster, 24 autres de la même session pour mesurer l'erreur. Le réseau apprend donc à être facile à calibrer.

## Lancer

Sous Windows, installer d'abord PyTorch avec CUDA depuis https://pytorch.org.

```sh
pip install -r requirements.txt
curl -LO https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

Télécharger ensuite le dataset original (`MPIIFaceGaze.zip`, 940 Mo, pas la version normalisée) depuis [la page de MPIIFaceGaze](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/gaze-based-human-computer-interaction/its-written-all-over-your-face-full-face-appearance-based-gaze-estimation), puis le décompresser ici.

```sh
python prepare.py MPIIFaceGaze face_landmarker.task
python train.py yeux.npz
```

Pour un premier essai rapide : `python train.py yeux.npz --etapes 500 --groupes 2`.

## Lire le résultat

Le tableau compare trois méthodes sur des personnes absentes de l'entraînement, avec les mêmes calibrations :

- **centre** : ignore les yeux. Une méthode qui ne fait pas mieux ne sert à rien.
- **régression** : celle de la page de test.
- **CNN** : le modèle.

Les scores ne sont pas comparables à ceux de la page : le dataset a d'autres écrans, d'autres webcams, et des calibrations tirées au hasard au lieu d'une grille.

## État

Code vérifié de bout en bout sur des images synthétiques. Pas encore entraîné sur MPIIFaceGaze, donc aucun résultat à annoncer.

## Licence des données

MPIIFaceGaze est sous licence CC BY-NC-SA 4.0, pour un usage scientifique non commercial, et demande de citer l'article. Le code est sous MIT, mais les poids entraînés sur ces données ne doivent pas être utilisés commercialement.
