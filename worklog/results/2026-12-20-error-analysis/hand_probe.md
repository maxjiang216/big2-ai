# hand_probe (gen 20 on gen-23 self-play, 2026-12-20)

Produced by `nn/interp/hand_probe.py`; see `worklog/2026-12-19-clean-data-climb/2026-12-20-01-summary.md`.

```
fact                       mean  ceiling     inp       z
plays                      4.61    0.919   0.577   0.798
loose_singles              2.38    0.923   0.305   0.690
cards_in_big               5.39    0.875   0.718   0.744
n_distinct_moves          17.94    0.985   0.809   0.883
has_pair                   0.94    0.997   0.266   0.637
n_pair                     3.07    0.999   1.000   0.965
has_triple                 0.55    1.000   0.744   0.644
n_triple                   0.73    0.997   1.000   0.823
has_full_house             0.53    0.986   0.712   0.636
n_full_house               2.06    0.974   0.854   0.797
has_bomb                   0.13    1.000   0.982   0.863
n_bomb                     0.88    0.979   0.904   0.795
has_straight5              0.40    0.996   0.632   0.704
n_straight5                1.23    1.000   0.691   0.847
has_straight6+             0.30    0.998   0.594   0.687
n_straight6+               1.92    1.000   0.444   0.741
has_double_straight        0.52    0.994   0.502   0.511
n_double_straight          1.08    0.997   0.465   0.524
has_triple_straight        0.04    0.979   0.168   0.151
n_triple_straight          0.04    0.936   0.159   0.143

value error (result - v) explained, held-out R^2 (0 = nothing systematic missed):
  earlier public concepts      -0.0000
  hand facts only              +0.0002
  both                         +0.0003
  raw hand counts + sizes      -0.0005
  control: + opponent real hand +0.1607
```
