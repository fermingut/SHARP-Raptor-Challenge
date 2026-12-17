# The SHARP-Raptor Challenge

Machine learning challenge on the **SHARP-Raptor Database**, a supersonic benchmark for airfoil surface pressure
prediction. Given the freestream Mach number and the angle of attack, predict the pressure coefficient (C<sub>p</sub>)
at the 8,181 surface points of an F-22 Raptor airfoil section. The data come from RANS CFD simulations that cover
subsonic, transonic and supersonic conditions (Mach 0.3–1.5, angle of attack 0°–5°).

- **Website**, with the database, the methods, the results and the leaderboard:
  https://fermingut.github.io/SHARP-Raptor-Challenge/
- **Kaggle competition**, with the data and the submissions: https://www.kaggle.com/competitions/sharp-raptor-challenge
- **Paper**: coming soon.
- **pyLOM**, the library used for the baselines: https://github.com/ArnauMiro/pyLowOrder

## How to participate

1. Join the competition on Kaggle and download the data from its *Data* tab:

   | File | Content |
   |---|---|
   | `train.csv` | 224 training flight conditions, one row per surface point: `id, case_id, point_id, aoa, mach, cp` |
   | `validation_cases.csv` | `case_id` of the 44 training conditions used for validation in the paper |
   | `test.csv` | 56 test flight conditions, with the same columns except `cp` |
   | `airfoil_coordinates.csv` | coordinates `x, y` of each `point_id` (the same points for all the conditions) |
   | `sample_submission.csv` | format of a submission: `id, case_id, point_id, CP` |

2. Train a model that predicts the C<sub>p</sub> of each surface point from the Mach number and the angle of attack
   (in degrees). The coordinates of the points can also be used as inputs.
3. Predict the test conditions and upload a CSV file with the format of `sample_submission.csv` to Kaggle.
   Submissions are scored with the root mean square error (RMSE) of C<sub>p</sub> over all the test points.

The leaderboard is on Kaggle. The Results section of the website shows it too, updated daily, together with the
baselines of the paper.

## Example notebooks

The `notebooks/` folder contains examples that train baselines of the paper with pyLOM:

- `02_train_mlp_vanilla.ipynb`: multilayer perceptron (pointwise model).
- `03_train_diffusion_model.ipynb`: diffusion transformer (global model).

The notebooks are being updated to the final version of the dataset.

## Citation

<!-- BEGIN site:citation -->
If you use the SHARP-Raptor Database or this challenge, please cite:

```bibtex
@misc{sharpraptor2026,
      title={The SHARP-Raptor Database: A Supersonic Machine Learning Benchmark for Airfoil Surface Pressure Prediction and Related Regression Challenge},
      author={Jaraiz, Miguel and Ramos, David and Guti{\'e}rrez, Ferm{\'\i}n and S{\'a}nchez-Dom{\'\i}nguez, Miguel and Lacasa, Lucas and Valero, Eusebio and Rubio, Gonzalo},
      year={2026},
      eprint={coming soon},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={coming soon},
      }
```

If you use pyLOM, please also cite:

```bibtex
@misc{pyLOM,
      author={Eiximeno, Benet and Begiashvili, Beka and Guti{\'e}rrez, Ferm{\'\i}n and Ramos, David and Jaraiz, Miguel and Yeste, Pablo and Ladr{\'o}n, {\'A}ngel and Becerra, Nicol{\'a}s and S{\'a}nchez-Dom{\'\i}nguez, Miguel and Franc{\'e}s-Belda, V{\'\i}ctor and Robledo, Isaac and Nieto-Centenero, Javier and Miro, Arnau and Rubio, Gonzalo and Lacasa, Lucas and Castellanos, Rodrigo and Sanmiguel, Carlos and Andr{\'e}s, Esther and Valero, Eusebio and Lehmkuhl, Oriol},
      title={pyLOM: Low order modelling in Python},
      year={2022},
      publisher={Barcelona Supercomputing Center},
      journal={GitHub repository},
      url={https://github.com/ArnauMiro/UPM_BSC_LowOrder},
      doi={10.5281/zenodo.10598565},
      }
```
<!-- END site:citation -->

## Acknowledgements

<!-- BEGIN site:acknowledgements -->
Grant PLEC2023-010251 funded by MICIU/AEI/10.13039/501100011033. The TIFON project (file number MIG-20232039) is funded by the Centro para el Desarrollo Tecnológico y la Innovación (CDTI), with the support of the Ministerio de Ciencia e Innovación, through the TransMisiones 2023 initiative of the Programa Estatal para Catalizar la Innovación y el Liderazgo Empresarial, within the Plan Estatal de Investigación Científica, Técnica y de Innovación 2021–2023.

<p align="center">
  <img src="docs/src/images/funding/miciu_cdti_aei.jpg" alt="Gobierno de España, Ministerio de Ciencia, Innovación y Universidades, CDTI and Agencia Estatal de Investigación" width="560">
</p>

The authors also acknowledge funding from the European Union (project HERFUSE) under GA No 101140567. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or Clean Aviation Joint Undertaking. Neither the European Union nor Clean Aviation JU can be held responsible for them. L. Lacasa acknowledges partial support from project CSxAI (PID2024-157526NB-I00) funded by MICIU/AEI/10.13039/501100011033/FEDER, UE, project María de Maeztu (CEX2021-001164-M) funded by MICIU/AEI/10.13039/501100011033, and from the European Commission Chips Joint Undertaking project No. 101194363 (NEHIL).

<p align="center">
  <a href="https://commission.europa.eu/index_en"><img src="docs/src/images/funding/european_commission.png" alt="European Commission" height="48"></a>
  <a href="https://www.aei.gob.es/"><img src="docs/src/images/funding/miciu_aei.svg" alt="MICIU and AEI" height="48"></a>
  <a href="https://erc.europa.eu/homepage"><img src="docs/src/images/funding/erc.png" alt="European Research Council" height="48"></a>
</p>
<!-- END site:acknowledgements -->

## License

The code of this repository is released under the MIT License (see `LICENSE`).
