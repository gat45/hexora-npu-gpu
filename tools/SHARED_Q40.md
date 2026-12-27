# OnePlus 15 — utiliser les poids existants avec Hexora

Profil précis du [relevé CPH2747](https://github.com/gat45/rvs-snap/blob/main/reverse/PROBE_QWEN4_CPH2747.md).
Un GGUF v3 de 13 408 242 336 octets et 40 couches Q4_0 de 452 984 832 octets chacune.
Le contrôle lit les extrémités, la taille et l’en-tête. Il ne valide pas chaque poids.
Les fichiers de vision et de génération spéculative sont hors périmètre.

## Lecture sur le téléphone

Compiler tools/shared_q40.c avec le NDK pour arm64, puis utiliser le binaire
qwen4_serve de ce projet. Le lanceur ne modifie aucun droit. Le processus qui le lance
doit déjà être autorisé à lire le dossier et à exécuter le serveur.
Utiliser des chemins fiables, sans modification ou mise à jour concurrente du modèle.
Le serveur rouvre les chemins après le contrôle. Ne pas exposer un service privilégié
sur le réseau. Garder SELinux actif. Un refus de lecture arrête le lancement.

```sh
B=/data/user/0/com.mobiinfer.demo/files/models/qwen4-35b-a3b-q40
./shared_q40 "$B"
```

Le contrôle seul doit afficher Q40_READ_OK. En cas d’échec, vérifier l’identité du processus,
la variante du modèle et la présence du répertoire experts-htp-tiled à la racine du lot ou dans models.
Ne pas effacer les données ni désinstaller l’application qui stocke les poids.

## Inférence locale

Définir MOTEUR_API_KEY dans l’environnement avec une valeur aléatoire privée de
64 chiffres hexadécimaux minuscules. Ne pas la commiter. Lancer depuis le dossier
contenant les deux binaires de confiance.

```sh
./shared_q40 "$B" "$PWD/qwen4_serve"
```

Le processus devient qwen4_serve sur 127.0.0.1:8081. Aucun serveur MobiInfer requis.
La clé contrôle l’accès client. HTTP local ne certifie pas l’identité du serveur.
Vérifier le démarrage effectif du binaire de confiance avant de saisir la clé.
En cas de port occupé, ne pas connecter le harnais.

Dans [op15-assistant](https://github.com/gat45/op15-assistant/tree/feat/shared-q40-cph2747-20261227),
ouvrir Diagnostics, toucher l’état du serveur et saisir la clé. Le fichier privé hexora.key
est exclu des sauvegardes Android. Effacer la valeur dans la boîte de dialogue rétablit le port 8080.
Le harnais n’ouvre aucun poids. Les contrôles de démarrage de llama-server restent séparés.
Le serveur actuel limite la réponse à 128 jetons et ne garantit pas la grammaire GBNF.

Dans [ToRc-android](https://github.com/gat45/ToRc-android/tree/feat/shared-q40-cph2747-20261227),
deux usages distincts sont possibles.

* Avec autorisation de lecture locale, exécuter `torc shared-q40-probe "$B"` ou
  `python3 android/hexora_shared.py --probe "$B"`. Le lecteur Rust SharedQ40
  conserve les descripteurs ouverts, lit un expert dans un tampon réutilisable et expose le GGUF.
  Ce format tuilé n’est pas destiné aux noyaux ToRc classiques. Aucune conversion .torc.
* Pour générer via Hexora sans autorisation de lecture des poids, définir la même clé
  dans le processus client et exécuter `python3 android/hexora_shared.py --chat Bonjour`.

## Tests hors téléphone

Depuis ce dépôt avec les deux branches côte à côte, sous Linux avec Python 3 et cc,

```sh
python3 tools/test_shared_q40.py ../ToRc-android/android/hexora_shared.py
```

Ces tests emploient des fichiers creux temporaires et un serveur simulé.
Ils ne mesurent ni la précision ni le débit réel. Les deux sondes natives et le harnais
doivent encore être validés sur l’appareil.
