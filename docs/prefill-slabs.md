# Prefill par lots sur les banques existantes

Base 44e6981. Le décodage garde son chemin séquentiel et le recouvrement
des experts résidents et manquants. Aucun deuxième tampon de préchargement.
Le manifeste Cargo du dépôt publié pointe désormais sur les fichiers à la racine.

- HEXORA_PREFILL_BATCH=1 par défaut. Plage de 1 à 32. Plusieurs couches
  PLE imposent une largeur de 1 car leur historique est partagé.
- Avec 8, chaque couche traite les huit positions dans l'ordre causal.
  Les entrées PLE ne voient que leur préfixe. Les états SSM et KV avancent
  position par position. Seule la dernière position calcule les logits.
- Sur CPU les trois matrices du routeur et des projections gate/up de
  l'expert partagé sont parcourues par ligne sur plusieurs entrées.
- Sur DSP, HEXORA_PREFILL_DSP=1 exige HEXORA_DENSE_BATCH=1, HEXORA_DSPQUEUE=1
  et le chemin dense NPU. La commande 12 transmet ces trois projections pour
  toutes les positions du lot. Elle réutilise le noyau par position, sans
  GEMM HMX multiligne. Il faut reconstruire le client et le squelette DSP.
  Les binaires déjà suivis dans npu/build restent inchangés.
- Chaque position utilise le groupe MoE et les slabs de main. La prédiction
  inter-couches est suspendue dans les lots de plusieurs positions. Le cache
  reste partagé. Les experts identiques ne sont pas regroupés entre positions.

## Validation

Sur la machine hôte, cargo test --offline --release --lib valide 43 tests.
Le test de parité compare 500 entrées synthétiques pour les largeurs
1, 2, 3, 8, 16 et 32. Logits finaux, convolution, états récurrents et logits
suivants sont identiques bit à bit. Deux couches SSM, aucune PLE ni attention.
Le profil HEXORA_PROF=1 contient 1034 blocs pour ces six parcours et leurs
six décodages. Le test de paquet C vérifie les largeurs 2 à 32 avec un noyau
simulé. Les simulations de banque utilisent le pas de 8192 octets du client
et du DSP pour un expert de test de 1728 octets. Sept scénarios passent
avec et sans recouvrement, sorties vérifiées dans l'ordre du routeur.

Oracle hors ligne sur les 316 accès de gat45/hexora, commit f06ca27f,
profiler/qwen4/top2.csv. Avec --per-layer --k 2 --slots 2 3 4, les défauts
LRU/Belady groupés donnent 221/221, 87/80, 8/8. Les 8,05 % évitables à
trois places par couche constituent une borne sur cette trace uniquement.

## Contrôle matériel restant

Comparer le même GGUF et les mêmes experts sur CPH2747, avec 500 entrées
identiques et au moins 64 jetons générés. Tester séparément les largeurs
1 et 8 puis la commande 12. Vérifier HX_PREFILL_DSP et le nombre de lignes
sous HEXORA_PROF=1. Comparer les répertoires neufs de logits FP32 via
tools/compare_decode.py avec --require-npu, --baseline-logits et
--candidate-logits. Refaire les chronométrages sans traces ni écritures.
Rejeter toute erreur, tout repli ou changement de logits. Inclure un passage
avec PLE et un contexte franchissant la limite QSA.

## Mesures CPU synthétiques

Commande cargo test --offline --release --lib bench_prefill -- --ignored --nocapture.
Trois séries de 21 paires alternées après échauffement, médiane par configuration.
Les colonnes indiquent des jetons/s sur la petite fixture, sans extrapolation au téléphone.

| Série | Prefill 1 | Prefill 8 | Gain | Décodage après 1 | Après 8 | Variation |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3376,28 | 3889,65 | +15,21 % | 3199,39 | 3090,49 | −3,40 % |
| 2 | 3120,23 | 3433,92 | +10,05 % | 2997,02 | 2865,21 | −4,40 % |
| 3 | 3227,17 | 3799,70 | +17,74 % | 3116,39 | 3183,14 | +2,14 % |
