# Looked at and left out, with the reason

The 4 bugs of the two proof reports: ca27c096 (R35), b50b0207 (R38), 64fd1dd3 (R39) are in. The fourth, a minus zero
of decay_solve scheduled for a GPU, has NO fix on main at 0fb76316 (searched all commits), so the rule leaves it out.
It is looked at apart as a possible bug of clean main.

| Commit | Why it is out |
|---|---|
| 61eca163, 973a3c72, 253bea97 | which rows a batch holds: the drawing of batches is out by the rule |
| 05854b5b, 62abcdb5, 09dcdfa3, f33bde6d, 93fbac62 | reading files |
| 3958d580 | its change was taken back by c0eb9877 (R36), the step before it was the right one |
| c0585623 | the check of the order missed two stores in one state. No program is known where the planner made such a plan |
| 0c0d4d60, e5afe679, 8a64da50, 42f9e1ba, 21e65141, 5740db84, 4fc7da47, 5bf70bda, 658d6e45 | refusal, panic or hang, no wrong number |
| 5dd32296, c15fd975, 4ed8d953, e8ef5dfc, 89f45309 | a wrapped size changes a decision or a report, not a value. The arena size is R10 |
| 352e29b0 | more memory, the message names no wrong value |
| acc0eb10 | a format with finer steps, both formats do what they say |
| 40e4b45f | the value loaded too early is dropped |
| 3bb60586 | the message says that no CUDA model had such a matrix |
| 0440f24f, 1f640823, bf0e9715, 453e3d5b, 523189dd, 121bfe6d, 33e86d0e, 70f9408c | the code did not compile or load |
| b7814107, 57024705, f5162443, 9f207478, d29a9d8a, 0d3b92c3, 225743e8 | speed, the message says the same bits |
| 2aa874a9 | two GPUs wait for each other |
| 4849409e, 0530914d | an upload too many |
| 2a43ed4b, 9462db9f, 328f8eee | cache of compiled steps: a crash, or a check that did not run |
| c4f2f1b9, 3fbc5b77, 54de5d83, 722afc92, fac7da0c, f3f3dbb0, e46bbef3, 6eed1373, 35e41309 | samplers of text |
| 111a81a3, d85f6ac3, 3d948973 | the front end and the readers of models |
| b342561b, 5f088c34, f8d6847b, d1cbcd9e, ae934837, b813d531 | the self check, not the step |
| da44832b, 87623476 | scoring and analysis |
| 453e0c54, 8d218260, 896f6d29, 2c6d381e, e2e70f8a, a2fe02ce, 6c428951, cefdc66c, 94f3f509, c3a0bab7, 73c377db, b433d7a4, 04859403, aaf8d6ba, be374f0a, 7101cc61 and the like | more memory than planned |

Pull requests: the history has 3871 commits and only 3 titles name a pull request. GitHub was not asked. "unknown" means that
the message and the notes of the project do not say how the bug was found.
