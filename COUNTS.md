
## caught

| check | real | only it, real | planted | only it, planted |
|---|---|---|---|---|
| a 60 fixed seeds, same bits | 0 of 37 | 0  | 10 of 40 | 0  |
| b 10 minutes of new seeds, same bits | 0 of 30 | 0  | 6 of 26 | 1 S5 |
| c-a-1e-5 a with 1e-5 | 0 of 37 |   | 9 of 40 |   |
| c-a-1e-3 a with 1e-3 | 0 of 37 |   | 9 of 40 |   |
| c-b-1e-5 b with 1e-5 | 0 of 30 |   | 6 of 26 |   |
| c-b-1e-3 b with 1e-3 | 0 of 30 |   | 6 of 26 |   |
| d finite differences, 60 and new seeds | 1 of 37 | 0  | 7 of 40 | 0  |
| e PyTorch, stored values and to_torch | 2 of 37 | 0  | 26 of 40 | 0  |
| f Z3 proofs and all 2^32 inputs | 2 of 37 | 0  | 5 of 40 | 0  |
| g checks of plan and schedule in each build | 1 of 37 | 1 R11 | 5 of 40 | 0  |
| h loads and stores of the C | 0 of 37 | 0  | 3 of 40 | 0  |
| i CUDA code run as C | 3 of 37 | 2 R05 R06 | 18 of 40 | 0  |
| j hand-written tests that are left | 6 of 37 | 3 R04 R21 R36 | 37 of 40 | 5 C3 M2 O3 P3 P5 |

real: 10 of 37 by any check, by none: R02 R03 R08 R09 R10 R14 R16 R17 R18 R19 R20 R22 R23 R24 R25 R26 R27 R29 R30 R31 R32 R35 R37 R38 R39 R40 R41

planted: 40 of 40 by any check, by none: no bug

## caught or stopped with an internal error

| check | real | only it, real | planted | only it, planted |
|---|---|---|---|---|
| a 60 fixed seeds, same bits | 1 of 37 | 0  | 15 of 40 | 0  |
| b 10 minutes of new seeds, same bits | 1 of 30 | 0  | 11 of 26 | 1 S5 |
| c-a-1e-5 a with 1e-5 | 1 of 37 |   | 14 of 40 |   |
| c-a-1e-3 a with 1e-3 | 1 of 37 |   | 14 of 40 |   |
| c-b-1e-5 b with 1e-5 | 1 of 30 |   | 11 of 26 |   |
| c-b-1e-3 b with 1e-3 | 1 of 30 |   | 11 of 26 |   |
| d finite differences, 60 and new seeds | 1 of 37 | 0  | 7 of 40 | 0  |
| e PyTorch, stored values and to_torch | 2 of 37 | 0  | 28 of 40 | 0  |
| f Z3 proofs and all 2^32 inputs | 2 of 37 | 0  | 5 of 40 | 0  |
| g checks of plan and schedule in each build | 1 of 37 | 0  | 6 of 40 | 0  |
| h loads and stores of the C | 1 of 37 | 0  | 8 of 40 | 0  |
| i CUDA code run as C | 3 of 37 | 2 R05 R06 | 21 of 40 | 0  |
| j hand-written tests that are left | 7 of 37 | 3 R04 R21 R36 | 39 of 40 | 4 C3 M2 O3 P3 |

real: 10 of 37 by any check, by none: R02 R03 R08 R09 R10 R14 R16 R17 R18 R19 R20 R22 R23 R24 R25 R26 R27 R29 R30 R31 R32 R35 R37 R38 R39 R40 R41

planted: 40 of 40 by any check, by none: no bug

real bugs shown to be there: 37 of 41

cells without a result: 0 
failed: 
