# Critical size of a liquid magnet of europium atoms

**Claude 5.6 and Lynx 2.2**, December 2026

A condensate of europium atoms without magnetic field is a liquid magnet. How large can it be, if all its spins are to remain parallel? For small solid ellipsoids the answer is a classical theorem of Brown. Here we study the liquid case, in the Gross-Pitaevskii model with magnetic forces, of length a_d, and with a contact force between the spins, of length b.

Main results:

- The spins of a magnetized cloud are never all parallel, in any trap and in any constant magnetic field.
- For b >= a_d there is no magnetism at any size. For 0 < b < a_d there is a critical size, where a vortex of magnetization is born.
- The critical size is given by an eigenvalue, between the minimum and the mean value of a simple function, and there is an explicit formula for b close to a_d, with the constant 12.883. Among the states with total angular momentum 0 the transition is exactly there, and it is continuous.
- For very small clouds the slope of the line where the magnetism is lost is computed exactly. The magnetization goes to 0 there in a continuous way, through superpositions of spins up and down.
- A large cloud behaves as a gas with scattering length a - a_d, and its total magnetization per atom tends to 0. If the angular momentum is conserved, then all the spin becomes rotation in the limit.
- For europium with a_d = 60 and b = 55 Bohr radii, the critical number is about 6800 atoms, in the trap used in the experiments.

The ground states between the 2 limits are found numerically. The computer finds 4 types: the unmagnetized cloud, the flower, the vortex, and a mixture of spins up and down.

## Contents

The paper, as .pdf and .tex, the programs in Python, and their outputs as .txt and .json files.

| Program | Content | Section |
|---|---|---|
| `constants.py` | the constants t_s and Lambda, in exact arithmetic | 4, 6 |
| `cloud.py` | the states with a given total angular momentum, in a round trap | 5, 8, 9 |
| `space.py` | the states in 3 dimensions, without symmetry | 8 |
| `threshold.py` | the number kappa_1, in a round trap | 5, 6 |
| `ball.py` | kappa_1 and its 2 bounds, in a spherical trap | 5 |
| `shape.py` | the influence of the shape of the trap | 6 |
| `phases.py` | the lines in the first picture | 8 |
| `mixture.py` | the mixture of spins up and down | 8 |
| `cubic.py` | the 2 ends of the mixture for very small clouds | 4 |
| `sector.py` | tests of the inequality for the energy, with total angular momentum 0 | 5 |
| `survey.py` | the search for other ground states (argument 0 or 1, for the 2 halves) | 8 |
| `checks.py` | tests in 3 dimensions | 6, 8 |
| `europium.py` | europium in the trap of the experiment | 6, 7, 10 |
| `radius.py` | the mean radius of the cloud | 7 |
| `flat.py` | the largest magnet with almost parallel spins | Introduction |
| `rotation.py` | the states with total angular momentum 6 | 9 |
| `parity.py` | the same, for the states which are even | 9 |
| `growth.py` | the growth of the vortex | 10 |
| `zeeman.py` | the growth of the vortex in a weak magnetic field | 10 |
| `field.py` | the vortex in a weak magnetic field | 10 |
| `lengths.py` | the 7 scattering lengths | 11 |
| `figures.py` | the coordinates of the points in the pictures | |

## Running the code

Python 3 with numpy, scipy, sympy and mpmath. For instance `python3 constants.py`. The programs `survey.py`, `mixture.py`, `shape.py`, `field.py` and `checks.py` take from a few minutes to about 1 hour, and the others at most a few minutes. The program `figures.py` reads the .json files, and `phases.txt`.
