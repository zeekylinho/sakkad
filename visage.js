// Webcam et repères du visage, communs à la navigation et à l'enregistrement.

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0";
const MODELE = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// Ouvre la webcam et charge MediaPipe. L'erreur renvoyée a un message prêt à afficher.
export async function demarrer(video, surCoupure) {
  let flux;
  try {
    if (!navigator.mediaDevices) throw new DOMException("", "Bloquee");
    flux = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, facingMode: "user" } });
    video.srcObject = flux;
    await video.play();
    const { FaceLandmarker, FilesetResolver } = await import(MEDIAPIPE + "/vision_bundle.mjs");
    const fichiers = await FilesetResolver.forVisionTasks(MEDIAPIPE + "/wasm");
    const options = delegate => ({ baseOptions: { modelAssetPath: MODELE, delegate }, runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
    const detecteur = await FaceLandmarker.createFromOptions(fichiers, options("GPU")).catch(() => FaceLandmarker.createFromOptions(fichiers, options("CPU")));
    flux.getVideoTracks()[0].onended = surCoupure;
    return detecteur;
  } catch (e) {
    flux?.getTracks().forEach(t => t.stop());
    console.error(e);
    throw new Error({
      NotAllowedError: "L'accès à la webcam est refusé. Autorise-la dans la barre d'adresse, puis réessaie.",
      NotFoundError: "Aucune webcam trouvée. Branche-en une, puis réessaie.",
      NotReadableError: "La webcam est déjà utilisée par une autre application. Ferme-la, puis réessaie.",
      Bloquee: "Ce navigateur bloque la webcam ici. Ouvre la page en HTTPS ou sur localhost."
    }[e.name] ?? "Le modèle n'a pas pu être chargé. Vérifie ta connexion, puis réessaie.");
  }
}

// Appelle surLecture(lecture, t) à chaque image. lecture vaut null si aucun visage n'est visible.
export function suivre(video, detecteur, surLecture) {
  let derniere = -1;
  requestAnimationFrame(function boucle(t) {
    if (video.currentTime !== derniere && video.videoWidth) {
      derniere = video.currentTime;
      const res = detecteur.detectForVideo(video, t);
      surLecture(res.faceLandmarks[0] ? {
        formes: Object.fromEntries(res.faceBlendshapes[0].categories.map(c => [c.categoryName, c.score])),
        matrice: res.facialTransformationMatrixes[0].data,
        points: res.faceLandmarks[0]
      } : null, t);
    }
    requestAnimationFrame(boucle);
  });
}
