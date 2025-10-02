# Stuff model

## Overview
This contains the creation, evaluation, and application of my stuff model, trained on NCAA data. It can be used to get a sense of pitchers stuff from bullpens, live at bats, or other things. This repo contains info on how data was prepped, for completeness.

## Process
1) Data prep. First, making the CSVs have pitch differentials necessary for the stuff model. It also contains code to first make run value tables, and then apply xRV to each pitch. Then the training data is ready to be used to train the model.
2) Model building. The script contains info about how training is done, which creates a .pkl file that predicts stuff for every pitch.
3) Evaluation. In order to evaluate the effectiveness of the model, I wanted to see how well it did at predicting next season ERA, as compared to other traditional metrics. Since ERA isn't found in trackman data, I estimated it, using a linear transformation of wOBA to ERA. This was found using the 2025 NCAA era leaders and their wOBA, and given the fact that Tom Tango uses a similar linear translation between xwOBA to xERA. You can see that using past season stuff outperforms past season wOBA/ERA or FIP, but is outperformed by xFIP or K-BB%. Now as soon as we get 100 pitches into the current season, it outperforms any other metric. This is useful, as it could be used in bullpens or preseason pitching, to predict performance. 
4) Leaderboards: You can input a csv file, select the models, and then it will make the necessary additions of differentials, and calculate the stuff metric. It can arrange by pitch type, to make leaderboards from the whole csv, sorting by pitcher and by pitch type. By having multiple models, as we created overall, and versus each handedness, this can be used to determine pitch usage versus certain hitters.

## Credit
-Author: Olav Moeller