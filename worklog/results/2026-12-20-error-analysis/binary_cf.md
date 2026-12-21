# binary_cf: pass-or-play counterfactual playouts (gen 20, gens 21-23 self-play, 2026-12-20 night)

Produced by `scripts/binary_cf_run.sh` (run `bcf`); see the summary entry.

```
254,949 binary decisions, both arms played out

all: {'n': 254949.0, 'search_plays': 0.689, 'play_minus_pass': 0.07, 'ci': 0.002, 'search_said': 0.108, 'search_result': 0.496, 'always_play': 0.452, 'always_pass': 0.382, 'hindsight': 0.545}

by facing
                    n  search_plays  play_minus_pass     ci  search_said  search_result  always_play  always_pass  hindsight
facing                                                                                                                      
bomb            428.0         0.395            0.044  0.053        0.024          0.577        0.507        0.463      0.640
consecutive   18037.0         0.553            0.006  0.008        0.049          0.519        0.430        0.424      0.565
full house    14798.0         0.715            0.086  0.008        0.126          0.504        0.460        0.374      0.549
pair          43197.0         0.711            0.100  0.004        0.120          0.476        0.447        0.347      0.516
single       155288.0         0.727            0.080  0.002        0.123          0.496        0.460        0.380      0.549
straight      18043.0         0.410           -0.056  0.008       -0.017          0.506        0.392        0.447      0.557
triple         5158.0         0.740            0.129  0.014        0.165          0.518        0.483        0.354      0.560

by play_kind
                    n  search_plays  play_minus_pass     ci  search_said  search_result  always_play  always_pass  hindsight
play_kind                                                                                                                   
bomb          40285.0         0.228           -0.159  0.005       -0.100          0.688        0.491        0.650      0.729
consecutive   12384.0         0.691            0.079  0.009        0.109          0.442        0.399        0.320      0.489
full house    12286.0         0.798            0.120  0.009        0.156          0.472        0.448        0.328      0.517
pair          38106.0         0.768            0.125  0.005        0.142          0.452        0.438        0.313      0.492
single       137076.0         0.799            0.117  0.003        0.157          0.469        0.460        0.343      0.524
straight      10648.0         0.544            0.027  0.010        0.054          0.365        0.302        0.275      0.419
triple         4164.0         0.819            0.168  0.015        0.193          0.481        0.468        0.299      0.522

by phase
                 n  search_plays  play_minus_pass     ci  search_said  search_result  always_play  always_pass  hindsight
phase                                                                                                                    
me 1-5     45740.0         0.881            0.210  0.004        0.254          0.610        0.605        0.396      0.638
me 6-10    70154.0         0.731            0.093  0.004        0.140          0.556        0.511        0.418      0.600
me 11-16  139055.0         0.604            0.012  0.003        0.044          0.428        0.371        0.359      0.487

by opp_phase
                  n  search_plays  play_minus_pass     ci  search_said  search_result  always_play  always_pass  hindsight
opp_phase                                                                                                                 
opp 1-3     30551.0         0.853            0.233  0.006        0.274          0.417        0.402        0.169      0.439
opp 4-7     61552.0         0.724            0.092  0.004        0.140          0.464        0.426        0.334      0.506
opp 8-16   162846.0         0.644            0.031  0.002        0.065          0.523        0.471        0.440      0.580

by band
             n  search_plays  play_minus_pass     ci  search_said  search_result  always_play  always_pass  hindsight
band                                                                                                                 
3-7    37786.0          0.68            0.064  0.005        0.100          0.435        0.392        0.328      0.473
8-J    67435.0          0.68            0.071  0.004        0.107          0.449        0.407        0.336      0.486
Q-K   104157.0          0.74            0.085  0.003        0.126          0.488        0.458        0.374      0.543
A-2    45571.0          0.59            0.039  0.005        0.077          0.634        0.552        0.513      0.698

by facing x phase (play - pass, n)
              mean                      size                  
phase       me 1-5 me 6-10 me 11-16   me 1-5  me 6-10 me 11-16
facing                                                        
bomb           NaN   0.074    0.018      NaN    204.0    224.0
consecutive  0.500   0.042   -0.011    180.0   4142.0  13715.0
full house     NaN   0.166    0.063      NaN   3293.0  11505.0
pair         0.230   0.104    0.036   9055.0  14923.0  19219.0
single       0.201   0.098    0.012  36194.0  43231.0  75863.0
straight       NaN  -0.068   -0.053      NaN   2959.0  15084.0
triple       0.463   0.163    0.084    311.0   1402.0   3445.0

model vs search, held-out (5 folds by game): model 0.4971  search 0.4960  gain +0.0011 +- 0.0005  (agree 90.7%)
  where they disagree (23,604): model wins 0.320 vs search 0.308
facing       model_plays
bomb         False            17
             True             26
consecutive  False          1143
             True            635
full house   False           744
             True            538
pair         False          1485
             True           3019
single       False          5867
             True           7895
straight     False          1212
             True            595
triple       False           211
             True            217
```
