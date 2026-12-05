#set text(lang: "fr")

= Rapport TVID 
Groupe : Marjolain Dumont, Aurélien Marques, Augustin Hubert 

== Part A
1. Le flux qui sera sélectionné est le flux Jaggies.m2v, du fait qu’il ait été largement étudié pendant les cours, et que les détails d’entrelacement correct / incorrect sont manifeste et indiqués au sein du flux. 
2. `~/image/tvid/mpeg2dec/src/mpeg2dec ../../VIDEO/TP/videos/elementary/Jaggies1.m2v -o pgm`
3. Les PGM générés est un format qui respecte le format mais pas la sémantique du PGM. Les images générés contiennent le “magic number”, la bit depth et les dimensions de l’image décodée, contenant séparément la composante Y, puis, arrangés ligne par ligne, la composante V puis U. 
4. On modifieras mpeg2dec pour logger les “flags” de la `current_picture` :
    ```c
printf("TFF : %s, ", pic->flags & PIC_FLAG_TOP_FIELD_FIRST ? " true": "false");
printf("PROG : %s, ", pic->flags & PIC_FLAG_PROGRESSIVE_FRAME ? " true": "false");
printf("RFF : %s\n", pic->flags & PIC_FLAG_REPEAT_FIRST_FIELD ? " true": "false");
```
  C.F. `mpeg2dec.patch:107`
5. Le choix est fait de python, pour sa simplicité, et il est possible de palier à la lenteur de python à l'aide de la bibliothèque _numba_, qui effectue une compilation just in time de python, donnant des performances proches de celles du C aux parties critiques de l'application, voir les excéder grâce à la facilité d'ajouter du multithreading. 
6. OpenCV sera utilisé pour sa simplicité d'utilisation dans ce projet. 
8. Par simplicité, et étant donné que le format PGM utilisé n'est déjà pas standard, la cadence des images en `frame_period` est directement ajoutée dans l'image PGM en modifiant l'exporter PGM de mpeg2dec. 
== Part B

1. Le PID du flux qui nous intéresse est `0x1422`
2. `~/image/tvid/mpeg2dec/src/mpeg2dec ../VIDEO/TP/videos/ts/cnn.ts -o pgm -t 0x1422 files`
3. On remarque que la cadence vidéo est plus fluide, au prix d'une netteté verticale réduite. Les gestes et mouvements de l'annonceur sont plus fluide, tout comme les mouvements de l'hélicoptère, mais la forêt est moins nette. 
4. On remarque que, toutes les quelques centaines de frames, le flag `top_field_first` est modifié, en émettant des images progressives.
5. La séquence est déclarée comme non progressive. Ainsi ces variations seraient considérés comme hors spec, et le décodeur doit également être adapté hors spec pour pouvoir jouer convenablement la séquence
6. Ici, on se basera sur le flag progressive_frame loggé dans les fichier PGM pour décider de la façon dont une frame sera décodée.

== Part C
1. Le PID du flux qui nous intéresse est `0x3fd`
3. Dés que le gâteau apparaît avec les effets numériques, du jitter apparaît, et le gateau semble découpé en lignes et à trembler.

  On peut supposer que, lors du montage, les séquences avec les effets spéciaux ont eu la polarité inversée, et calculée en TFF, mais sont jouées en BFF. On voit donc les fields sauter d'une image à l'autre.
4. Le PID recherché est 0x3e9
5. Ici aussi, les flags progressive_frame sont incorrects et varient d'une image à l'autre. Cependant RFF et TFF sont utilisés pour effectuer du 3:2 pulldown. Les flags loggés par image rendent le décodage de ce pulldown plus aisé.

== Part D

1. Le désentrelaceur spatial amélioré faisant usage des 4 derniers fields donné dans le cours sera utilisé. 

  Le code est documenté : 
  
  `    # Here both out buffers are the bobbed decoded buffers, and prev are the already deinterlaced previous buffers
    # The idea is : step(FC) = max(|FN − PN|, |FC − PC|)
`
  La valeur de step, ainsi que de la taille des pixel group est configurable. 
  Le mode ‘X’ de donne un rendu similaire : le texte chinois et le logo sont nets tandis que le peigne est éliminé sur les mouvements.

Addendum : L'usage de numba et de njit rends le code python très performant et permets de décoder la vidéo non seulement en temps réel, mais peut également atteindre 300fps + en retirant l'affichage lent de OpenCV 