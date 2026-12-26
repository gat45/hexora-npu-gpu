# Experts Q4_0, cache et anticipation

Comparaison avec https://github.com/gat45/rvs-snap/blob/3f8e0b0129ecc29c268b76290d5f1bfb233ba2b1/libmobiinfer.c
(decompilation, indicateurs de configuration uniquement).

| Lignes | Observation | Hexora |
|---|---|---|
| 84075-84157 | Lecture du budget et rejet de configurations | Budget explicite HEXORA_BANK_MIB, maximum 512 emplacements, minimum un groupe |
| 84174-84266 | Fenetre et controle slots/backings | Part par couche et reserve commune quand le budget est insuffisant |
| 84267-84283 | Anticipation conditionnelle et pool partage | Conseils de lecture Linux seulement, aucun thread dedie |
| 84344-84382 | Microbatch, banques de prefill et fenetres | Aucun changement de prefill ici |

Le manifeste reverse/experts-manifest.json decrit 40 couches, 256 experts,
top 8, 3 matrices de 589824 octets par expert. Le fichier et les banques
etaient deja compacts dans 4ffd825. Le chemin memoire de secours utilisait
un cache par adresse et ajoutait 64 octets par tuile. Il utilise maintenant
une seule copie compacte par appel avec mapping immuable. Il peut etre plus
lent en cas de reutilisation frequente. Les tuiles denses avec biais restent
inchangees. Les anciens fichiers et les poids ne sont jamais reecrits.

Pour 256 places, 6 places privees par couche et 16 partagees. Avec 320
places ou plus, les groupes complets ont deja leur propre banque. Dans ce
cas l'anticipation des debordements ne fait aucune demande.

Protocole sur appareil avec le meme modele, meme prompt et memes options
pour 4ffd825 et cette branche. Recompiler le client et le skeleton ensemble.
Utiliser HEXORA_NPU=1 HEXORA_FEXP_SLOTS=0 HEXORA_BANK_MIB=433 et --require-npu.
Tester HEXORA_BANK_AHEAD=0 puis 1. HEXORA_BANK_PREFETCH=1 cible les absences
connues de la couche courante. HEXORA_BANK_AHEAD=1 conseille au plus deux
lectures pour la couche suivante avant le RPC. Apres deux echecs, attendre
huit passages avant de reessayer. Les routes reelles sont toujours recalculees.
Les descripteurs dupliques sont limites a 128, liberes a la fermeture.
HEXORA_FEXP_PROFILE=1 affiche les compteurs cumules. predicted_misses compte
les absences correctement anticipees, sans garantir que la lecture ait fini.
Le profilage est exclu des mesures de vitesse. Suivre dense-validation.md pour
les logits FP32 et le debit. Ne pas activer par defaut sans validation v81.

Tests sur fichiers synthetiques, 40 couches, 12 tokens, 8 routes, 1728 octets
par expert reduit, DSP simule. A 256 places avec routes fixes, 3840 lectures
LRU, 1728 avec les anciennes banques et 1200 avec les nouvelles. Routes
tournantes, 3840 lectures. Les octets de pread ne mesurent pas le trafic UFS.
Le microbenchmark compact_copy.c isole la copie de 3072 tuiles par expert.
