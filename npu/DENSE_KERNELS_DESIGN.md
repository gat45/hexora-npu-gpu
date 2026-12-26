# Design Hexora - noyaux denses Q4_K / Q6_K / Q4_0 sur HTP (propre, inspire)

But : remplacer les matvec denses CPU (~3,3 s des ~3,7 s/token) par nos
propres noyaux HTP. Principe general repris de la litterature MobiInfer
(activations Q8 par blocs de 32 + dot d'octets `vrmpy`, tuiles 32 lignes x
32 colonnes, echelles f16), mais format de tuile, code et protocole Hexora
propres.

## 1. Format de tuile Hexora `hexora-dense-v1` (par matrice)

Pour chaque bloc de 32 lignes x 32 colonnes (`r` ligne, `c` colonne) :

- 512 octets : 16 plans de 32 octets. Le plan `p` (0..15) contient pour
  chaque ligne `r` l'octet `(w[2p] , w[2p+1])` ou `w` sont les quants non
  signes 0..15 (meme arrangement que notre tuile expert, mais alimente par
  n'importe quel type GGUF au repack hote).
- 64 octets : `scale` f16 par ligne (32 valeurs) - deja multipliee par
  `d` GGUF et, pour Q4_K, par `sc[g]` du sous-bloc de 32 colonnes ;
- 64 octets : `bias` f16 par ligne pour Q4_K = `dmin * m[g]` du sous-bloc
  (mis a 0 pour Q4_0/Q6_K) ;
- 64 octets de padding zero -> 704 octets par tuile, alignee 64 o.
  (On peut reduire a 640 o en mettant scale+bias dans les 64 octets
  restants : 32 f16 scale + 32 f16 bias = 128 o -> 512 + 128 = 640 o
  exactement, aligne 128 o.)

Donc `hexora-dense-v1` : 640 octets = 512 quants + 32 f16 scale + 32 f16
bias, tuile 32x32.

## 2. Noyau matvec (M=1) - schema

1. Hote : quantifier `x` (float) en blocs de 32 -> `q[32]` int8, `d_act`
   f16, `sum_q`. (Notre code scalaire actuel, a vectoriser ensuite en HVX.)
2. Pour chaque tuile de colonnes `ct` (32 lignes de sortie) et chaque
   tuile de k `kt` :
   - charger les 4 x 128 o de quants (alignes), dezipper les nibbles
     (`vand`, `vlsr`, `vshuff`, `vmunpack`-style) ;
   - 8 x `vrmpy`/`vrmpyacc` avec les 4 octets de `q` (comme notre noyau
     expert Q8) ;
   - corriger `-8 * sum_q` (poids 0..15 -> -8..7) ;
   - convertir en f32, multiplier par `scale[ct,r]` (f16 x f16 via
     `Wsf_vmpy_VhfVhf`), soustraire `bias[ct,r] * sum_x` (Q4_K ; `sum_x`
     = somme des 32 x du sous-bloc, precalculee par kt) ;
   - accumuler dans un vecteur f32 de 32 lignes.
3. Boucle `kt` accumule dans le vecteur, stockage final seulement.

Q4_K : un bloc GGUF de 256 colonnes = 8 sous-blocs de 32; au repack, chaque
sous-bloc produit un scale/bias par ligne (factorise `d*sc`, `dmin*m`), donc
la meme tuile 32x32 s'applique (8 tuiles k par bloc 256). Q6_K : quant sur
6 bits signes + `d*sc` -> dezippage 6 bits a ecrire (2 nibbles + 2 bits
haut), scale f16, bias=0. Q4_0/Q8_0 : cas directs.

## 3. Hote (Rust + client C)

- Au chargement (une fois, hors timing token), repacker chaque tenseur
  dense du trunk en `hexora-dense-v1` et l'uposer dans un slab HTP
  persistant (taille trunk tuile ~ 13,4 Go x (640/576) ~ 14,9 Go : ne
  rentre pas en RAM ; donc slabs a la demande par couche/tenseur avec
  cache LRU, ou flux par blocs avec double buffer).
- Priorite : sortie `output.weight` Q6_K (1 Go, matvec le plus lourd),
  puis projections d'attention/GDN, HC, shared expert, routeur.
- Matvec : un appel DSP par tenseur (ou vague `opbatch` Hexora IDL d'une
  couche) ; x et y en floats, poids en slab.

## 4. Ordre de realisation

1. Noyau `dense_q4_0` + repack hote Q4_0 -> tuile 640 + test parite contre
   `row_dot` (plus simple, valide la chaine).
2. Noyau `dense_q6_k` (tete de sortie) -> mesurer le gain sur 1 token.
3. Noyau `dense_q4_k` (projections) -> mesurer.
4. Brancher dans `WeightStore::matvec` derriere `HEXORA_NPU=1`, cache de
   slabs, puis opbatch par couche.
