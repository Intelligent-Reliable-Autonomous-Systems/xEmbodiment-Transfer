To record a demo to the same dataset:
python scripts/record/record_human_demo.py --dataset-name classifier_demo_all --task "Pick up lots of cubes with 1 hand" --num-episodes 1 --resume

To process the episode:
python scripts/perception/track_human_demo.py --dataset _data/classifier_demo_all --episode 11
And also start all servers:
hamer_server
foundationpose_server
sam3_server --offload-video-to-cpu

To prepare data for LSTM:
python scripts/classifier/prepare_data.py --dataset _data/classifier_demo_all --out lstm_data.npz

To run training:
python scripts/classifier/train.py --data lstm_data.npz
To adjust the model params:
python scripts/classifier/train.py --data lstm_data.npz --hidden 16 --epochs 100 --seeds 5


FIRST LSTM + linear classifier try:
Loaded 10 episodes, up to 72 frames, 166 features; 6 yes / 4 no

Leave-one-out:
    epoch   50  loss 0.0629
    epoch  100  loss 0.0214
    epoch  150  loss 0.0127
    epoch  200  loss 0.0085
    epoch  250  loss 0.0083
    epoch  300  loss 0.0057
  held out episode   0  true=1  P(feasible)=0.99
    epoch   50  loss 0.0648
    epoch  100  loss 0.0223
    epoch  150  loss 0.0127
    epoch  200  loss 0.0085
    epoch  250  loss 0.0084
    epoch  300  loss 0.0063
  held out episode   1  true=1  P(feasible)=0.99
    epoch   50  loss 0.0481
    epoch  100  loss 0.0167
    epoch  150  loss 0.0096
    epoch  200  loss 0.0068
    epoch  250  loss 0.0061
    epoch  300  loss 0.0051
  held out episode   2  true=0  P(feasible)=0.03
    epoch   50  loss 0.0457
    epoch  100  loss 0.0158
    epoch  150  loss 0.0101
    epoch  200  loss 0.0074
    epoch  250  loss 0.0060
    epoch  300  loss 0.0047
  held out episode   3  true=0  P(feasible)=0.92
    epoch   50  loss 0.0661
    epoch  100  loss 0.0209
    epoch  150  loss 0.0119
    epoch  200  loss 0.0077
    epoch  250  loss 0.0082
    epoch  300  loss 0.0052
  held out episode   4  true=1  P(feasible)=0.99
    epoch   50  loss 0.0661
    epoch  100  loss 0.0212
    epoch  150  loss 0.0125
    epoch  200  loss 0.0079
    epoch  250  loss 0.0084
    epoch  300  loss 0.0058
  held out episode   5  true=1  P(feasible)=0.99
    epoch   50  loss 0.0496
    epoch  100  loss 0.0180
    epoch  150  loss 0.0105
    epoch  200  loss 0.0062
    epoch  250  loss 0.0058
    epoch  300  loss 0.0048
  held out episode   7  true=0  P(feasible)=0.03
    epoch   50  loss 0.0682
    epoch  100  loss 0.0218
    epoch  150  loss 0.0127
    epoch  200  loss 0.0073
    epoch  250  loss 0.0072
    epoch  300  loss 0.0056
  held out episode   8  true=1  P(feasible)=0.99
    epoch   50  loss 0.0643
    epoch  100  loss 0.0255
    epoch  150  loss 0.0133
    epoch  200  loss 0.0081
    epoch  250  loss 0.0079
    epoch  300  loss 0.0067
  held out episode   9  true=1  P(feasible)=0.02
    epoch   50  loss 0.0506
    epoch  100  loss 0.0170
    epoch  150  loss 0.0099
    epoch  200  loss 0.0060
    epoch  250  loss 0.0052
    epoch  300  loss 0.0044
  held out episode  10  true=0  P(feasible)=0.01

Confusion matrix (rows = true, cols = predicted):
            pred no  pred yes
  true no         3         1
  true yes        1         5
Accuracy 80%   Balanced accuracy 79%   (always-yes baseline: accuracy 60%, balanced 50%)

Training final model on all episodes ...
    epoch   50  loss 0.0671
    epoch  100  loss 0.0152
    epoch  150  loss 0.0122
    epoch  200  loss 0.0065
    epoch  250  loss 0.0076
    epoch  300  loss 0.0034
Saved feasibility_lstm.pt

Report: It got 8/10 examples correct. Might have memorized the training episodes, and became overconfident which we can see in wrong answers the model is still super confident instead of giving unsure result. Can be issues with each demo type appearing only once, therefore, model learns correlations and not reasons.

Workaround: Record more demos of the similar tasks, but with a litle different settings and cube colors to avoid data leakage.



SECOND run:
Loaded 22 episodes, up to 72 frames, 202 features; 13 yes / 9 no

Leave-one-out:
  held out episode   0  true=1  P(feasible)=0.11
  held out episode   1  true=1  P(feasible)=0.01
  held out episode   2  true=0  P(feasible)=0.90
  held out episode   3  true=0  P(feasible)=0.94
  held out episode   4  true=1  P(feasible)=0.81
  held out episode   5  true=1  P(feasible)=0.37
  held out episode   7  true=0  P(feasible)=0.01
  held out episode   8  true=1  P(feasible)=0.00
  held out episode   9  true=1  P(feasible)=0.01
  held out episode  10  true=0  P(feasible)=0.00
  held out episode  11  true=1  P(feasible)=1.00
  held out episode  12  true=1  P(feasible)=1.00
  held out episode  13  true=1  P(feasible)=0.99
  held out episode  14  true=1  P(feasible)=0.12
  held out episode  15  true=0  P(feasible)=0.02
  held out episode  16  true=0  P(feasible)=0.35
  held out episode  17  true=1  P(feasible)=1.00
  held out episode  18  true=0  P(feasible)=1.00
  held out episode  19  true=1  P(feasible)=1.00
  held out episode  20  true=1  P(feasible)=0.99
  held out episode  21  true=0  P(feasible)=0.50
  held out episode  22  true=0  P(feasible)=0.01

Confusion matrix (rows = true, cols = predicted):
            pred no  pred yes
  true no         5         4
  true yes        6         7
Accuracy 55%   Balanced accuracy 55%   (always-yes baseline: accuracy 59%, balanced 50%)

Training final model on all episodes ...
Saved feasibility_lstm.pt

Result: Old and new demos were having different cube colors and the model said no to majority of old videos and yes to majority of new, so model possible learnt colors instead of anything else.


Workaround: Make features independent of colors, so get rid of cube color feature? Will start with adding 13 more demonstrations that I came up with ideas for to mix up colors even more, and see what happens, and then change the strategy.


THIRD run:
Loaded 37 episodes, up to 100 frames, 202 features; 19 yes / 18 no

Leave-one-out:
  held out episode   0  true=1  P(feasible)=0.53  (seeds 0.35-0.77)
  held out episode   1  true=1  P(feasible)=0.65  (seeds 0.47-0.73)
  held out episode   2  true=0  P(feasible)=0.44  (seeds 0.26-0.86)
  held out episode   3  true=0  P(feasible)=0.52  (seeds 0.46-0.62)
  held out episode   4  true=1  P(feasible)=0.58  (seeds 0.40-0.81)
  held out episode   5  true=1  P(feasible)=0.53  (seeds 0.35-0.71)
  held out episode   7  true=0  P(feasible)=0.24  (seeds 0.18-0.29)
  held out episode   8  true=1  P(feasible)=0.45  (seeds 0.32-0.64)
  held out episode   9  true=1  P(feasible)=0.20  (seeds 0.13-0.28)
  held out episode  10  true=0  P(feasible)=0.15  (seeds 0.11-0.21)
  held out episode  11  true=1  P(feasible)=0.83  (seeds 0.71-0.91)
  held out episode  12  true=1  P(feasible)=0.92  (seeds 0.89-0.95)
  held out episode  13  true=1  P(feasible)=0.75  (seeds 0.61-0.94)
  held out episode  14  true=1  P(feasible)=0.45  (seeds 0.20-0.68)
  held out episode  15  true=0  P(feasible)=0.46  (seeds 0.20-0.74)
  held out episode  16  true=0  P(feasible)=0.52  (seeds 0.38-0.78)
  held out episode  17  true=1  P(feasible)=0.92  (seeds 0.91-0.95)
  held out episode  18  true=0  P(feasible)=0.78  (seeds 0.52-0.93)
  held out episode  19  true=1  P(feasible)=0.83  (seeds 0.67-0.90)
  held out episode  20  true=1  P(feasible)=0.71  (seeds 0.58-0.87)
  held out episode  21  true=0  P(feasible)=0.43  (seeds 0.30-0.57)
  held out episode  22  true=0  P(feasible)=0.54  (seeds 0.34-0.84)
  held out episode  23  true=1  P(feasible)=0.31  (seeds 0.19-0.49)
  held out episode  24  true=0  P(feasible)=0.70  (seeds 0.40-0.91)
  held out episode  25  true=0  P(feasible)=0.68  (seeds 0.59-0.75)
  held out episode  26  true=0  P(feasible)=0.34  (seeds 0.09-0.73)
  held out episode  27  true=0  P(feasible)=0.23  (seeds 0.19-0.32)
  held out episode  28  true=1  P(feasible)=0.33  (seeds 0.25-0.43)
  held out episode  29  true=0  P(feasible)=0.34  (seeds 0.07-0.65)
  held out episode  30  true=1  P(feasible)=0.53  (seeds 0.33-0.69)
  held out episode  31  true=0  P(feasible)=0.36  (seeds 0.21-0.45)
  held out episode  32  true=0  P(feasible)=0.45  (seeds 0.37-0.56)
  held out episode  33  true=0  P(feasible)=0.65  (seeds 0.50-0.79)
  held out episode  34  true=1  P(feasible)=0.86  (seeds 0.78-0.94)
  held out episode  35  true=1  P(feasible)=0.84  (seeds 0.78-0.90)
  held out episode  36  true=1  P(feasible)=0.29  (seeds 0.24-0.39)
  held out episode  37  true=0  P(feasible)=0.87  (seeds 0.80-0.91)

Confusion matrix (rows = true, cols = predicted):
            pred no  pred yes
  true no        10         8
  true yes        6        13
Accuracy 62%   Balanced accuracy 62%   (always-yes baseline: accuracy 51%, balanced 50%)

Training final model(s) on all episodes ...
Saved feasibility_lstm.pt

Result: model is mostly choosing to stay on the coin flip .40-.60 instead of being sure in majority of the answers, probably because of the left and right hands doing same tasks but in features they are different, and also because of the cube colors probably.

Workaround: work on feature representation



