// Reconnaissance des gestes par seuils. C'est la référence que le modèle devra battre :
// il aura la même forme, (formes, t) => { geste, niveaux }.

const DECLENCHE = 0.6, RELACHE = 0.3; // part de l'amplitude mesurée pendant la calibration
const DUREE_BOUCHE = 500, DUREE_YEUX = 1000;

export const mesurer = f => ({
  sourcils: (f.browInnerUp + f.browOuterUpLeft + f.browOuterUpRight) / 3,
  bouche: f.jawOpen,
  yeux: Math.min(f.eyeBlinkLeft, f.eyeBlinkRight)
});

// profil : { sourcils, bouche, yeux }, chacun avec { repos, max } mesurés pendant la calibration
export function parSeuils(profil) {
  // Un geste part une seule fois, puis attend que le visage se relâche.
  const maintien = (duree, haut, bas) => {
    let debut = null, parti = false;
    return (v, t) => {
      if (v < bas) { debut = null; parti = false; }
      else if (v >= haut) debut ??= t;
      else if (!parti) debut = null;
      if (parti || debut === null || t - debut < duree) return false;
      return parti = true;
    };
  };
  const clicGauche = maintien(80, DECLENCHE, RELACHE), clicDroit = maintien(DUREE_BOUCHE, DECLENCHE, RELACHE), pause = maintien(DUREE_YEUX, DECLENCHE, RELACHE);

  return (formes, t) => {
    const v = mesurer(formes), part = k => Math.max(0, (v[k] - profil[k].repos) / (profil[k].max - profil[k].repos));
    const niveaux = { sourcils: part("sourcils"), bouche: part("bouche"), yeux: part("yeux") };
    // Ouvrir la bouche fait souvent monter les sourcils : la bouche l'emporte.
    const g = clicGauche(niveaux.bouche > RELACHE ? 0 : niveaux.sourcils, t), d = clicDroit(niveaux.bouche, t), p = pause(niveaux.yeux, t);
    return { geste: p ? "pause" : d ? "droit" : g ? "gauche" : null, niveaux };
  };
}
