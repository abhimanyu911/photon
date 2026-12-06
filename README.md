# PHOTON: Physics-Informed Optical Tokenization for Universal Real-Time Modeling and Simulation

PHOTON (Physics-Informed Optical Tokenization) is a representation framework for
electromagnetic waves, derived directly from the nonlinear response function, that underpins
machine-learning surrogates of nonlinear frequency conversion. A compact transformer
operating on these tokens models both χ⁽²⁾ sum-frequency generation and χ⁽³⁾ four-wave
mixing, upholds the phase rules of each by construction, and delivers sub-millisecond
inference per pulse.

Summary paper: [`paper/CLEO_2027_PHOTON.pdf`](paper/CLEO_2027_PHOTON.pdf) (A. Borthakur and
S. Carbajo, submitted to CLEO 2027).

## The idea

The Nth-order polarization is a convolution of the field with the time-domain susceptibility,

```math
P^{(N)}(t) = \varepsilon_0 \int \chi^{(N)}(\tau_1, \ldots, \tau_N)\, E(t-\tau_1) \cdots E(t-\tau_N)\, d\tau_1 \cdots d\tau_N .
```

Two properties of this integral dictate what the inputs of a network ought to be.

1. **The medium is time invariant**, such that every output frequency is a sum of input
   frequencies. Expressing each wave as an envelope $a_j$ on a carrier $\bar\omega_j$ and
   grouping terms by the net count $n_j$ (number of $a_j$ minus number of $a_j^{*}$) yields,
   exactly,

```math
P^{(N)}(t) = \sum_{n} P_n(t)\, e^{\,i (n_1 \bar\omega_1 + n_2 \bar\omega_2) t},
\qquad P_n \to P_n\, e^{\,i (n_1 \theta_1 + n_2 \theta_2)} \ \text{ when } \ a_j \to a_j e^{\,i\theta_j}.
```

   The integers $n = (n_1, n_2)$ constitute the **phase tag** of a generated wave,
   specifying the carrier it resides on and how its phase tracks the phases of the inputs.

2. **Far from resonance the response is instantaneous**, such that the source of each
   generated wave is a pointwise monomial of the envelopes, $P_n(t) \approx \varepsilon_0\,
   \chi_n\, a_1^{n_1}(t)\, a_2^{n_2}(t)$ with $a^{-1} \equiv a^{*}$ (for example $a_1 a_2$ for
   SFG and $a_p^2 a_s^{*}$ for FWM).

These two properties inform the representation:

- every wave and every source monomial is partitioned into sparse **time-frequency tiles**
  through a windowed Fourier transform about its own carrier, rendering the tokens
  independent of wavelength;
- the **monomial is formed pointwise and tiled as its own token group**, which hands the
  network the nonlinear basis;
- each group carries its **tag** $n$, and a product of tokens may feed a group only when the
  tags of its factors sum to the tag of that group.

Although the propagation map from source to output is nonlinear, it must commute with phase
rotations of the inputs, which forces the form

```math
A_{\mathrm{out}}(L) = W\big(|a_1|, |a_2|, p\big) \cdot a_1^{n_1} a_2^{n_2},
```

where $W$ is a linear operator on tag-$n$ tokens, dependent solely on phase-free quantities
and the physical parameters $p$. It is this operator that the transformer learns.

## Results (from the summary paper, one seed)

| Model | Parameters | SFG composite error | SFG, new chirp | SFG, new high intensity | FWM spectral error (%) | FWM, new temperature | FWM, new energy | FWM, new fibre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM [Hirschman 2026] / FusionNet [Zhang 2025] | 143.5M / 5.4M | 0.976 | 0.933 | 0.913 | 3.15 | 9.95 | 20.7 | 77.3 |
| PHOTON, two specialists | 0.29M each | 0.0045 | 0.0071 | 0.0160 | 0.38 | 0.71 | 10.9 | 11.4 |
| PHOTON, one χ⁽ᴺ⁾ model | 0.57M | 0.0043 | 0.0070 | 0.0159 | 0.29 | 0.53 | 19.6 | 18.3 |
| PHOTON, one χ⁽ᴺ⁾ model | 0.95M | 0.0038 | 0.0065 | 0.0151 | 0.24 | 0.52 | 12.5 | 12.5 |
| PHOTON, two specialists | 0.95M each | 0.0024 | 0.0038 | 0.0108 | 0.19 | 0.38 | 15.1 | 9.7 |

- The 0.95M specialists lower the composite error of the 143.5M-parameter LSTM 409-fold and
  the spectral error of FusionNet 16-fold. Baselines were re-implemented on the same data.
- With the model, data and training held fixed and the representation alone varied, the
  tokens lower the output-field error 23-fold for SHG and 92-fold for SFG relative to plain
  time-frequency tiles with rotary positions.
- One χ⁽ᴺ⁾ model trained on both processes matches two specialists of the same total size
  and obeys both phase rules to $10^{-13}$.
- Inference (0.95M models, batch of 64): 0.59 ms per pulse for SFG, 7.3 times faster than
  the GPU split-step solver; 0.42 ms for FWM, 3.2 times faster than split-step.

## Layout

```
photon/                    the experiment, one module per part
  settings.py              run options, output folders, shared model settings
  physics_fwm.py           split-step solver and metrics for FWM in a gas-filled capillary
  physics_sfg.py           32,768-point split-step solver and composite error for SFG
  tiles.py                 time-frequency tiles on two grids, and their inverse
  representation.py        phase tags, the monomial (lift), the tag selection rule, the tokenizer
  model.py                 the PHOTON transformer (phase-respecting maps, product layer, attention)
  datasets.py              SFG and FWM datasets built from fixed seeds; saved baseline results
  training.py              validation metrics, checkpoints, training loop
  runs.py                  stage: train or load the specialists and the general model
  evaluation.py            stage: test errors, phase-rule check, tile coverage
  report.py                stage: summary tables, results.json
  figures.py               stage: headline figure
  export_example.py        stage: the median-error test pulse shown in Fig. 1
  timing.py                stage: inference time and FLOPs against split-step and the baselines
scripts/
  run_headline_experiment.py   runs every stage in order
  make_fig1.py                 redraws Fig. 1 from the exported example
paper/
  CLEO_2027_PHOTON.pdf
```

`settings`, `physics_*`, `tiles`, `representation` and `model` define the method and are
lightweight to import, for example `from photon.model import Ours` (importing `settings`
creates the output folder and writes `config.json`). `datasets` and the stage modules
execute upon import, building data, training and evaluating, which is how the runner
orchestrates them.

## Run

One GPU. Requires PyTorch, NumPy and Matplotlib (`pip install -r requirements.txt`).

```bash
PHOTON_BASE_DIR=./sparse-rep python scripts/run_headline_experiment.py
PHOTON_BASE_DIR=./sparse-rep python scripts/make_fig1.py
```

Checkpoints are written every 10 minutes to `$PHOTON_BASE_DIR/chiN_story`, allowing a rerun
to resume. Under Colab, leaving `PHOTON_BASE_DIR` unset directs the run to
`MyDrive/sparse-rep`. Both datasets are simulated on the GPU from fixed seeds at start-up,
obviating any download.

The baseline rows (LSTM, FusionNet, earlier specialists) are read from saved result files
in `$PHOTON_BASE_DIR/v8264_varied_params`, `chi3_fusionnet_cep` and `chiN_balance`. As those
folders are not part of this repository, the experiment in their absence still trains and
evaluates the PHOTON models while omitting the baseline comparisons.

## Provenance

This code was developed as a single Colab notebook cell, which is partitioned here at its
section boundaries. The imports between modules were generated and verified through static
analysis, ensuring that no name is undefined and that no module reads a name defined later.
The partitioned version has not been re-run end to end, and the numbers above originate
from the notebook runs.

## Citation

A. Borthakur and S. Carbajo, "PHOTON: Physics-Informed Optical Tokenization for Universal
Real-Time Modeling and Simulation," submitted to CLEO 2027.
