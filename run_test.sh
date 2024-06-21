#!/bin/bash
folder=$1
for lambda in 0.0025 0.01 0.025 0.0483 0.0932
do
    python eval.py --cuda --dataset ~/database/RGB-NIR --entropy-estimation --lambda $lambda --load-checkpoint $folder/lambda_$lambda/checkpoint_best_loss.pth.tar
done