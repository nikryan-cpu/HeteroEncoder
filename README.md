# HeteroEncoder

How much does reinforcement learning change the quality of sequences produced by a conditional variational autoencoder?

This project studies molecular generation as a sequence modelling problem. The model represents molecules as strings in the SMILES notation. I compare a supervised model with a version fine-tuned using REINFORCE. The application is computational research on potential drug candidates for the protein VEGFR2.

[Results](#results) · [Model](ML/src/model.py) · [Training logs](ML/pre-trained/) · [Setup](#setup)

## Results

In a comparison using 1,000 generation attempts, the share of valid strings increased from 83% to 98% after fine-tuning. Validity alone says little about whether a model repeats familiar examples, so the comparison also tracks novelty and duplication.

| Metric | Supervised | After fine-tuning | What it measures |
| --- | ---: | ---: | --- |
| Validity | 83% | 98% | Whether RDKit can parse the generated SMILES |
| Novelty | 68% | 96% | Whether a molecule is absent from the reference dataset, including the training and validation examples |
| Uniqueness | 65% | 94% | Whether the generated sample contains distinct molecules |
| Scaffold retention | 80% | 94% | Whether a molecule contains the specified structural pattern |

These figures describe the original sample comparison. The archived summary does not specify every denominator or give uncertainty estimates across repeated runs.

### Reading the logs

The [fine-tuning log](ML/pre-trained/rl_log.csv) tracks a different population. In the [logging code](ML/src/rl_train.py), `novel_pct` and `unique_epoch_pct` both require the structural pattern. The former checks against the reference data and the latter checks against earlier outputs in the same epoch. Both use all attempts in the epoch as the denominator. These columns therefore cannot be substituted directly for the sample-level percentages above.

## Model and objective

The [encoder](ML/src/model.py) combines a GRU representation of the input string with numerical descriptors. Two linear layers produce the mean and log variance of a Gaussian latent distribution. The decoder takes a sampled latent vector and a scalar condition, then predicts the sequence one token at a time.

The [supervised objective](ML/src/train.py) combines next-token cross-entropy with a weighted KL divergence. With $T$ denoting the set of non-padding target positions in a batch and $B$ the batch size, the loss is

$$
\mathcal{L} =
-\frac{1}{|T|}\sum_{(i,t)\in T}\log p_\theta(x_{i,t}\mid x_{i, \lt t},z_i,c_i)
+\frac{\beta}{B}\sum_{i=1}^{B}D_{\mathrm{KL}}\big(q_\phi(z_i\mid x_i,d_i) \,\|\, \mathcal{N}(0,I)\big).
$$

Here $d_i$ denotes the descriptors and $c_i$ the decoder condition. The default KL weight is $\beta=0.005$. The implementation averages the reconstruction term over tokens and the KL term over examples, so the reported loss is a weighted training objective.

![Supervised training and validation loss](https://github.com/user-attachments/assets/cabdbeb1-d657-4d41-8159-b8c855ad4f26)

During fine-tuning, REINFORCE uses a sequence-level reward. The distinction between novelty and uniqueness matters here. A model can produce a molecule absent from the reference data and still repeat it many times in one epoch.

![Average reward and generation metrics during reinforcement learning](https://github.com/user-attachments/assets/c3f38e78-7a41-4d08-bd70-7f4fe902227d)

## Scope and limitations

The metrics above describe generated representations. A valid, previously unseen string provides no experimental evidence of protein binding, biological activity or safety. The project also includes computational screening, docking and molecular dynamics. Those simulations provide estimates that require independent validation.

The [dataset](ML/data/dataset.csv), [training history](ML/pre-trained/training_log.csv) and [saved model files](ML/pre-trained/) are available for inspection. The saved generation outputs are filtered, so counting their rows cannot recover the number of invalid attempts.

## Setup

The documented environment uses Python 3.12. From a clean working directory, run

```sh
git clone https://github.com/nikryan-cpu/HeteroEncoder.git
cd HeteroEncoder
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ML/main.py --help
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell.

## Repository guide

| Path | Contents |
| --- | --- |
| [ML](ML/) | Model, training code, generation and analysis |
| [core](core/) | Shared paths and run records |
| [Screening](Screening/) | Computational analysis of generated candidates |
| [Docking](Docking/README.md) | Documentation for the simulations on the SKIF supercomputer |
| [MD](MD/) | Molecular dynamics analysis |
| [runs](runs/) | Selected archived outputs |

License files in subdirectories apply to their respective components. See the terms in [HPLib](HPLib/LICENSE), [chemplus](Docking/chemplus-main/LICENSE) and [chemnotes](Docking/chemnotes-main/LICENSE).
