# Bio Inspired Systems Lab Record

**23CS5BSBIS, B.M.S. College of Engineering**  
Mahesh T R (1BM24CS158)  
Guide: Nishmitha K

The seven Python experiments on this branch follow the applications in the observation book.

| Program | Application |
| --- | --- |
| 1 | Fitness maximisation with a genetic algorithm |
| 2 | Bukin function minimisation with particle swarm optimisation |
| 3 | Image thresholding with ant colony optimisation |
| 4 | Classification with Cuckoo Search |
| 5 | Job scheduling with the grey wolf optimiser |
| 6 | Travelling salesman search with a parallel cellular algorithm |
| 7 | Damped signal fitting with a gene expression algorithm |

Use Python 3.10 or later. The programs require only the standard library.

```sh
python experiments.py
python experiments.py 2
python experiments.py --json results.json
```

The commands run all seven experiments, run Program 2 individually, and export all results as JSON, respectively. The programs use a fixed random seed. The image, classification data, and fitted waveform are synthetic. The scheduling and tour programs use the durations and city coordinates specified in the source.

The repository history begins with the course example linked in the Word reference. The `mahesh-bis-record` branch contains the implementations for the observation book. [Upstream repository](https://github.com/monisharcs24/BIS-lab)
