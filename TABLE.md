| bug | a | a 1e-5 | a 1e-3 | b | b 1e-5 | b 1e-3 | d | e | f | g | h | i | j |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R01 softmax over a long row adds small terms to an f32 sum: loss | - | - | - | - | - | - | - | - | - | - | - | **caught** | **caught** |
| R02 a step with an index out of range reports the error but stil | - | - | - | not run | not run | not run | - | - | - | - | - | - | - |
| R03 the built C program trains with t = 0 and lr = 0 without fla | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R04 max and min of +0 and -0 give another zero in C than in the  | - | - | - | - | - | - | - | - | - | - | - | - | **caught** |
| R05 a model made in malloc memory reads garbage as the pointer o | - | - | - | not run | not run | not run | - | - | - | - | - | **caught** | - |
| R06 GCC 13.3 removes the call of a kernel that widens bf16: othe | - | - | - | not run | not run | not run | - | - | - | - | - | **caught** | - |
| R07 on Windows the index of a tensor of more than 2^31 values wr | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| R08 an input shorter than the program says is read past its end | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R09 a release build takes a .fgir whose pad end wraps around: wr | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R10 sizes that add up to 2^64 bytes give C with an arena of 0 by | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R11 an output that is also the new value of a param reads anothe | error | error | error | error | error | error | - | - | - | **caught** | error | - | error |
| R12 the gradient of x^z at x = 0, z = 0 is NaN instead of 0 | - | - | - | - | - | - | **caught** | **caught** | - | - | - | - | - |
| R13 the gradient through sqrt at 0 is NaN instead of 0 | - | - | - | - | - | - | - | **caught** | **caught** | - | - | - | **caught** |
| R14 the gradient of x^z in z is 0 for x < 0 where it is NaN | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R15 at a tie of max or min the first operand gets the whole grad | - | - | - | - | - | - | - | - | **caught** | - | - | - | **caught** |
| R16 at a tie of reduce_max the first value gets the whole gradie | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R17 an f64 run rounds to bf16 and f16 twice: the lower neighbor  | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R18 GCC 13 with AVX-512 drops one branch of a where: its element | - | - | - | not run | not run | not run | - | - | - | - | - | - | - |
| R19 x ** 2 and x ** -1 differ in the last bit between C and inte | - | - | - | not run | not run | not run | - | - | - | - | - | - | - |
| R20 two steps at once share the room of a thread in a convolutio | - | - | - | not run | not run | not run | - | - | - | - | - | - | - |
| R21 accumulate takes any number of the batch as the weight of a  | - | - | - | - | - | - | - | - | - | - | - | - | **caught** |
| R22 accumulate with the largest number of a batch as divisor tra | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R23 accumulate with a sum of weights as divisor trains on anothe | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R24 accumulate keeps no groups for a sum that is spread over the | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R25 a shifted causal mask counts as a whole one: other logits wi | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R26 the cache drops keys that shifted attention still reads: oth | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R27 a batch on several GPUs runs two GEMMs where one GPU runs on | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R28 a GPU copies new sums over those that another GPU still read | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| R29 a sort of rows whose batches share one index reads the wrong | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R30 a kernel without loops runs in all threads: a scalar state g | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R31 steps of two lengths share f16 copies of the weights: one tr | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R32 evaluation in pieces rounds to f16: loss 3.41549993 for 3.41 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R33 on arm64 with pages of 64 KiB giving back a range clears the | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| R34 on Android C and interpreter call another exp: other last bi | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| R35 batch.customer == 16777217 also matches 16777216 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R36 a GRPO step whose groups all tie skips the optimizer: AdamW  | - | - | - | - | - | - | - | - | - | - | - | - | **caught** |
| R37 GRPO trains a tied group on rounding noise of 1e-13 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R38 a param that a pad of nothing updates becomes 0 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R39 one value put into two states: the second state is never wri | - | - | - | - | - | - | - | - | - | - | - | - | - |
| R40 a build with the portable GEMM and CBLAS uses FMA: not the b | - | - | - | not run | not run | not run | - | - | - | - | - | - | - |
| R41 the copied cache of a model that reads n-grams continues wit | - | - | - | - | - | - | - | - | - | - | - | - | - |
| A1 tanh slope sign | - | - | - | - | - | - | **caught** | **caught** | **caught** | - | - | - | **caught** |
| A2 permute not inverted | - | - | - | error | error | error | **caught** | **caught** | **caught** | **caught** | - | error | **caught** |
| A3 matmul B slope ignores ta | error | error | error | error | error | error | **caught** | error | **caught** | error | error | error | error |
| A4 max tie not shared | - | - | - | - | - | - | - | - | **caught** | - | - | - | **caught** |
| A5 second reader's slope lost | - | - | - | - | - | - | **caught** | **caught** | - | - | - | **caught** | **caught** |
| A6 decay scan off by one | - | - | - | - | - | - | **caught** | **caught** | - | - | - | - | **caught** |
| A7 dropout step and run swapped | - | - | - | - | - | - | **caught** | **caught** | - | - | - | - | **caught** |
| A8 window ignored in mask slope | - | - | - | - | - | - | **caught** | **caught** | - | - | - | - | **caught** |
| O1 beta1 in second moment | - | - | - | - | - | - | - | **caught** | - | - | - | - | **caught** |
| O2 eps under the root | - | - | - | - | - | - | - | **caught** | - | - | - | - | **caught** |
| O3 decay sign | - | - | - | - | - | - | - | - | - | - | - | - | **caught** |
| O4 clip scales up | - | - | - | - | - | - | - | **caught** | - | - | - | - | **caught** |
| O5 sums not reset | - | - | - | - | - | - | - | **caught** | - | - | - | **caught** | **caught** |
| O6 sums not averaged | - | - | - | not run | not run | not run | - | **caught** | - | - | - | - | **caught** |
| O7 target weights unused | - | - | - | - | - | - | - | **caught** | - | - | - | - | **caught** |
| P1 in place one kernel early | error | error | error | error | error | error | - | - | - | **caught** | error | **caught** | **caught** |
| P2 freed one step early | error | error | error | error | error | error | - | error | - | **caught** | error | **caught** | **caught** |
| P3 later loop's read ignored | - | - | - | - | - | - | - | - | - | - | - | - | **caught** |
| P4 recompute sorts operands | **caught** | **caught** | **caught** | **caught** | **caught** | **caught** | - | **caught** | - | - | - | **caught** | **caught** |
| P5 in place under a transpose | - | - | - | - | - | - | - | - | - | - | error | - | **caught** |
| P6 head slope of first piece only | - | - | - | - | - | - | - | - | - | - | - | **caught** | **caught** |
| P7 gap too small | error | error | error | error | error | error | - | **caught** | - | **caught** | error | error | error |
| S1 fused pad offset | **caught** | **caught** | **caught** | **caught** | **caught** | **caught** | - | **caught** | - | **caught** | **caught** | **caught** | **caught** |
| S2 slice of slice offset | **caught** | **caught** | **caught** | **caught** | **caught** | **caught** | - | **caught** | - | - | - | **caught** | **caught** |
| S3 window one too long | - | - | - | **caught** | **caught** | **caught** | - | **caught** | - | - | - | **caught** | **caught** |
| S4 KV cache overwritten | error | error | error | **caught** | **caught** | **caught** | - | **caught** | - | - | **caught** | **caught** | **caught** |
| S5 scatter over live value | - | - | - | **caught** | **caught** | **caught** | - | - | - | - | - | - | - |
| S6 grouped rows misread | - | - | - | not run | not run | not run | - | **caught** | - | - | - | **caught** | **caught** |
| S7 ta batch folded | **caught** | **caught** | **caught** | not run | not run | not run | - | **caught** | - | - | - | **caught** | **caught** |
| C1 chunk reads past end | **caught** | **caught** | **caught** | not run | not run | not run | - | **caught** | - | - | - | **caught** | **caught** |
| C2 stride of outer loop | - | - | - | not run | not run | not run | - | **caught** | - | - | **caught** | - | **caught** |
| C3 restrict on shared memory | - | - | - | not run | not run | not run | - | - | - | - | - | - | **caught** |
| C4 GEMM keeps last block | **caught** | **caught** | **caught** | not run | not run | not run | - | - | - | - | - | **caught** | **caught** |
| C5 wide sum in f32 | **caught** | - | - | not run | not run | not run | - | **caught** | - | - | - | - | **caught** |
| C6 strided conv last column | **caught** | **caught** | **caught** | not run | not run | not run | - | **caught** | - | - | - | - | **caught** |
| M1 narrow rounding lost | **caught** | **caught** | **caught** | not run | not run | not run | - | **caught** | - | - | - | **caught** | **caught** |
| M2 forward reads rounded | - | - | - | not run | not run | not run | - | - | - | - | - | - | **caught** |
| M3 bf16 ties up | **caught** | **caught** | **caught** | not run | not run | not run | - | - | **caught** | - | - | **caught** | **caught** |
| M4 int8 state truncated | - | - | - | not run | not run | not run | - | - | - | - | - | **caught** | **caught** |
| M5 q4 halves swapped | - | - | - | not run | not run | not run | - | **caught** | - | - | - | **caught** | **caught** |
| S7-old  | **caught** | **caught** | **caught** | not run | not run | not run | - | **caught** | - | - | - | **caught** | - |
| S2-old  | **caught** | **caught** | **caught** | not run | not run | not run | - | **caught** | - | - | - | - | - |
| C3-old  | - | - | - | not run | not run | not run | - | - | - | - | - | - | - |
| C1-old  | - | - | - | not run | not run | not run | - | **caught** | - | - | - | **caught** | **caught** |
| M2-old  | - | - | - | not run | not run | not run | - | - | - | - | - | - | **caught** |
| C5-old  | **caught** | - | - | not run | not run | not run | - | **caught** | - | - | - | - | **caught** |
