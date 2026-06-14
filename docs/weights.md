These are the weights in Fig. 4. of the paper.

# Neurons

| Name                                  | tau    | theta  | class  |
| ------------------------------------- | ------ | ------ | ------ |
| contact sensor                        | -      | -      | sensor |
| motor                                 | -      | -      | motor  |
| y1                                    | 65.465 | -3.900 | neuron |
| y2                                    | 56.069 | 7.946  | neuron |
| y3                                    | 90.707 | -1.785 | neuron |
| self-position sensor                  | -      | -      | sensor |
| target sensor / constant value sensor | -      | -      | sensor |

## Weights

| from (tail)                           | to (head) | weight  |
| ------------------------------------- | --------- | ------- |
| contact                               | y1        | -1.752  |
| y1                                    | y1        | -13.805 |
| y1                                    | motor     | 13.011  |
| y1                                    | y3        | -13.988 |
| y1                                    | y2        | 9.994   |
| y3                                    | y1        | -5.588  |
| y2                                    | y1        | -6.876  |
| y3                                    | y3        | 8.036   |
| y3                                    | y2        | 10.117  |
| y2                                    | y2        | 2.591   |
| y2                                    | y3        | -14.843 |
| self-position sensor                  | y3        | -13.456 |
| target sensor / constant value sensor | y2        | 6.792   |
