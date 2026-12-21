# difficulty (gen 20 on gen-23 self-play, 2026-12-20)

Produced by `nn/interp/difficulty.py`; see `worklog/2026-12-19-clean-data-climb/2026-12-20-01-summary.md`.

```
decisions with 2+ moves: 108,591

class
nuanced                   0.816
binary                    0.149
obvious (stake < 1 pt)    0.035

by kind (values in win-chance points /100; close = best two within 1 point)
                                     share   moves  stake    gap  close  prior_cost  of_all_prior_cost
kind                                                                                                  
lead                                 0.401  17.094  0.228  0.066  0.206       0.025              0.518
single                               0.321   6.209  0.146  0.077  0.164       0.015              0.247
pair                                 0.059   5.167  0.143  0.083  0.146       0.022              0.068
single (2 moves)                     0.105   2.000  0.093  0.187  0.062       0.008              0.043
full house                           0.016   7.006  0.191  0.093  0.138       0.037              0.031
straight                             0.021   5.733  0.222  0.145  0.085       0.026              0.028
pair (2 moves)                       0.030   2.000  0.089  0.177  0.075       0.012              0.019
consecutive pairs/triples            0.012   6.122  0.197  0.124  0.104       0.028              0.018
lead (2 moves)                       0.012   2.000  0.073  0.146  0.073       0.011              0.007
triple                               0.002   6.891  0.230  0.104  0.105       0.054              0.006
consecutive pairs/triples (2 moves)  0.009   2.000  0.091  0.182  0.041       0.011              0.005
straight (2 moves)                   0.008   2.000  0.099  0.198  0.045       0.011              0.005
triple (2 moves)                     0.003   2.000  0.117  0.233  0.036       0.012              0.002
full house (2 moves)                 0.001   2.000  0.144  0.288  0.007       0.013              0.001
bomb                                 0.000   6.641  0.260  0.114  0.179       0.034              0.001

net-alone cost by phase and kind (mean, x100)
phase                                 1-5  6-10  11-16
kind                                                  
bomb                                  NaN  2.83   3.93
consecutive pairs/triples             NaN  4.21   2.56
consecutive pairs/triples (2 moves)  1.42  0.86   1.17
full house                            NaN  3.59   3.78
full house (2 moves)                  NaN  0.77   2.46
lead                                 1.50  2.68   2.64
lead (2 moves)                       1.15   NaN    NaN
pair                                 2.28  2.00   2.28
pair (2 moves)                       1.38  1.17   1.23
single                               1.37  1.58   1.46
single (2 moves)                     0.70  0.60   0.96
straight                              NaN  2.21   2.68
straight (2 moves)                    NaN  0.80   1.16
triple                                NaN  9.16   4.07
triple (2 moves)                     0.30  1.46   1.18
```
