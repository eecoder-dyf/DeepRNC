#!/bin/bash
folder=$1
dataset=$2
for lambda in 0.0025 0.01 0.025 0.0483 0.0932
do
    python eval.py --cuda --N 192 --dataset ~/database/$dataset --entropy-estimation --lambda $lambda --load-checkpoint $folder/lambda_$lambda/union_best_loss.pth.tar
done