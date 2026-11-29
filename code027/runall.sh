#!/bin/sh
# runall.sh -- reruns the programs, in about 12 minutes, writing their .log files.  The matrices of order 16 and 20 come
# from the catalogue of McKay: download his files from https://users.cecs.anu.edu.au/~bdm/data/hadamard.html, and save
# them as mckay/had16.txt and mckay/had20.txt, before running this.  The Butson matrices come from the catalogue of
# Lampio, Ostergard and Szollosi: download it from the Zenodo record 2585766, and extract it in the folder butson, so
# that the files are butson/matrices/BH-N-q.txt, including the 2 large files BH-12-12.txt and BH-16-4.txt, which come
# compressed, and must be unzipped there.  The screening of the catalogue takes about 25 minutes more, and the laptop
# programs at the end take from 15 minutes to 2 hours each, their outputs being in the folders name_output.  The program
# blocks.py reads the output of joshua.py, and simpleindex.py and indexthree.py read the output of ali.py.
set -x
python3 convert.py mckay/had16.txt 16 > convert.log 2>&1
python3 convert.py mckay/had20.txt 20 >> convert.log 2>&1
python3 subfactor.py > subfactor.log 2>&1
python3 isinglaw.py > isinglaw.log 2>&1
python3 complexglow.py > complexglow.log 2>&1
python3 glowmoments.py > glowmoments.log 2>&1
python3 defect.py > defect.log 2>&1
python3 arithmetic.py > arithmetic.log 2>&1
python3 congruence.py > congruence.log 2>&1
python3 affine.py > affine.log 2>&1
python3 specialization.py > specialization.log 2>&1
python3 crystal.py > crystal.log 2>&1
python3 opencases.py > opencases.log 2>&1
python3 circulant.py > circulant.log 2>&1
python3 circwild.py > circwild.log 2>&1
python3 fourierside.py > fourierside.log 2>&1
python3 berezin.py > berezin.log 2>&1
python3 designs.py > designs.log 2>&1
python3 simpleindex.py > simpleindex.log 2>&1
python3 indexthree.py > indexthree.log 2>&1
python3 isolated.py > isolated.log 2>&1
for f in $(ls butson/matrices/BH-*.txt | grep -v "BH-12-12\|BH-16-4" | sort -t- -k2,2n -k3,3n); do python3 screen.py $f; done > screen.log 2>&1
python3 classify.py > classify.log 2>&1
python3 conor.py butson/matrices/BH-12-12.txt
python3 ronda.py butson/matrices/BH-16-4.txt
python3 fury.py
python3 liston.py
python3 charles.py
python3 joshua.py
python3 blocks.py > blocks.log 2>&1
python3 dempsey.py
python3 ali.py
python3 royce.py
python3 wladimir.py
