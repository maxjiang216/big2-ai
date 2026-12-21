# Blind auto-interp explanations (SAE on 256-d trunk)

Written only from `runs/interp/dossiers/feature_*.txt` and `web/az_moves.json`. Predicates are in `predicates.py`.

| feature | explanation | value direction | confidence |
|---|---|---|---|
| 132 | I hold a long low straight that starts at 3 (7 to 10 cards, e.g. 3-4-5-6-7-8-9) in a mid-size hand (7-12 cards), and the trick is open. Fires whichever side is to move. Weak when the run is only 5 long or I must beat something. | up (most examples 0.8-0.98) | med |
| 144 | Me to move with a long low straight from 3/4 up to 9/10, after a history made mostly of single-card exchanges (I often opened with a single 4). Close to 132 but needs me to move and a singles-heavy history. | up (mostly 0.75-0.95) | low |
| 145 | Me to move against a LOW single (3-7) the opponent just led, usually right after the opponent beat my pair-run (e.g. [4 4 5 5] beaten by [8 8 9 9]) and I passed. My hand has a broken high run (10/J-Q-K-A-2) and no cheap single. | neutral/mixed (0.4-0.9) | med |
| 355 | A middle-to-high straight 7-8-9-10-J(-Q) that makes up most of a small hand (6-10 cards). Strongest when I'm leading an open trick and can dump it. Weak when the hand is large. | up (0.6-0.9) | med |
| 371 | Early in the hand a trick was just won by a multi-card combo (pairs run like [6 6 7 7 8 8], or full houses) and the player who passed still has about 16 cards (has hardly played). The winner now leads. | neutral (0.4-0.9) | med |
| 447 | I already dumped a HIGH straight (ending at Q/K) and the opponent passed and still has 15-16 cards. My remaining 8-11 cards are almost all low (3-6, with pairs/triples) and I hold no K/A/2. I'm leading. | DOWN (often 0.04-0.35) | high |
| 573 | Me to lead an open trick with a 5-6 card low straight from 3/4 (3-4-5-6-7) in a small hand (6-8 cards), while the opponent is nearly out (1-4 cards). This is the winning "dump the straight now" pattern. | UP strongly (0.9-1.0) | high |
| 652 | The opponent has exactly 1 card. Huge (about 20) when the opponent is to lead an open trick, about 5 when I'm to move, and weak at 2-3 cards. A "danger: opponent on its last card" detector. Its high activations sit at win chance about 1.0 when the opponent leads, which may be a quirk of how the value is shown. | down for me in real terms; shown win chance mixed | high |
| 723 | Opp to move, answering a single I just played (usually an A), while I hold a long 7..Q straight (7-8-9-10-J-Q) in a 7-15 card hand and the opponent is short (3-8 cards). | mixed (0.3-0.95) | med |
| 761 | A long single-card war in the history (many single exchanges, with A/2 trading), and I still hold a long straight (4/3 up to J/Q, 7+ cards). Often I now face the opponent's low pair [3 3] that my straight-heavy hand can't answer well. | down when facing the low pair (0.01-0.3), up when I lead | med |
| 828 | Late in the hand (long history full of single exchanges), I just led a LOW pair (usually 5-5, sometimes 3-3/6-6/7-7) and the opponent must answer. I hold only 1-5 cards. | neutral (0.15-0.8) | high |
| 967 | Earlier there was a plain straight-vs-straight exchange (one player's 5-6 card straight beaten by the other's), and I still hold a second low straight 3-4-5-6-7 (or 4..8). Fires on either side's turn. | mixed (down when I'm to move, about 0.1-0.4; up on opp's turn, about 0.8-0.9) | med |
