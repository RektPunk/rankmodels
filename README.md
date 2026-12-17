<div style="text-align: center;">
  <img src="https://capsule-render.vercel.app/api?type=transparent&height=300&color=gradient&text=rankmodels&section=header&reversal=false&height=120&fontSize=90&fontColor=ff5500">
</div>

Probabilistic ranking models and statistical methods.

```bash
pip install rankmodels
```

## Model overview

| Model                                                       | Input data                     | Statistical model              | Samples |                                                                                          Example                                                                                          |
| ----------------------------------------------------------- | ------------------------------ | ------------------------------ | :-----: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------: |
| [BradleyTerry](examples/bradley_terry.ipynb)                | Pairwise comparisons           | Logistic                       |    ✓    |     [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/bradley_terry.ipynb)     |
| [Thurstone](examples/thurstone.ipynb)                       | Pairwise comparisons           | Probit                         |    ✓    |       [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/thurstone.ipynb)       |
| [Davidson](examples/davidson.ipynb)                         | Pairwise comparisons with ties | Logistic with tie parameter    |    —    |       [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/davidson.ipynb)        |
| [RaoKupper](examples/rao_kupper.ipynb)                      | Pairwise comparisons with ties | Threshold-based                |    —    |      [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/rao_kupper.ipynb)       |
| [Mallows](examples/mallows.ipynb)                           | Complete rankings              | Kendall distance               |    ✓    |        [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/mallows.ipynb)        |
| [MallowsCayley](examples/mallows_cayley.ipynb)              | Complete rankings              | Cayley distance                |    ✓    |    [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/mallows_cayley.ipynb)     |
| [MallowsHamming](examples/mallows_hamming.ipynb)            | Complete rankings              | Hamming distance               |    ✓    |    [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/mallows_hamming.ipynb)    |
| [GeneralizedMallows](examples/generalized_mallows.ipynb)    | Complete rankings              | Stage-wise Kendall distance    |    ✓    |  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/generalized_mallows.ipynb)  |
| [BabingtonSmith](examples/babington_smith.ipynb)            | Complete or partial rankings   | Pairwise product               |    ✓    |    [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/babington_smith.ipynb)    |
| [MallowsBradleyTerry](examples/mallows_bradley_terry.ipynb) | Complete or partial rankings   | Bradley-Terry pairwise product |    ✓    | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/mallows_bradley_terry.ipynb) |
| [PlackettLuce](examples/plackett_luce.ipynb)                | Complete or partial rankings   | Sequential choice              |    ✓    |     [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/plackett_luce.ipynb)     |
| [Benter](examples/benter.ipynb)                             | Complete or partial rankings   | Stage-wise damped PL           |    ✓    |        [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RektPunk/rankmodels/blob/main/examples/benter.ipynb)         |

`—`: not supported. `✓`: can sample complete rankings.

## Choosing a model

- **Binary pairwise comparisons:** Use `BradleyTerry` for a logistic model or `Thurstone` for a probit model.
- **Pairwise comparisons with ties:** Use `Davidson` or `RaoKupper`, depending on the tie model.
- **Complete rankings with a common dispersion parameter:** Use `Mallows`.
- **Complete rankings where dispersion is defined by transposition distance:** Use `MallowsCayley`.
- **Complete rankings where dispersion is defined by misplaced-item distance:** Use `MallowsHamming`.
- **Complete rankings with stage-specific dispersion:** Use `GeneralizedMallows`.
- **Complete or partial rankings modeled through pairwise products:** Use `BabingtonSmith`.
- **Complete or partial rankings with Bradley-Terry pairwise structure:** Use `MallowsBradleyTerry`.
- **Complete or partial rankings:** Use `PlackettLuce` for a sequential choice model.
- **Complete or partial rankings with rank-dependent noise:** Use `Benter` for stage-wise damped sequential choice.
