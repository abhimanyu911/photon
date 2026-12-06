#!/usr/bin/env python3
"""Headline experiment of the CLEO 2027 summary: one chi(N) model against the chi(2) and chi(3)
specialists and the published baselines, on the combined SFG + FWM benchmark.

    SFG data  32,768-point dispersion-controlled sum-frequency generation, 100-slice split-step,
              varied crystals and random input phases, rebuilt exactly from fixed seeds
    FWM data  four-wave mixing in a gas-filled capillary over the parameter ranges of FusionNet
    models    chi(2) specialist (D64) | chi(3) specialist (D64) | general chi(N) model (D128)

The stages run in this order, each as one module of the `photon` package:

    settings -> physics_fwm, physics_sfg -> tiles -> representation -> datasets -> model
             -> training -> runs -> evaluation -> report -> figures -> export_example -> timing

Usage (one GPU; checkpoints are written every 10 minutes and a rerun resumes):

    PHOTON_BASE_DIR=./sparse-rep python scripts/run_headline_experiment.py
    python scripts/run_headline_experiment.py --skip-timing

Outputs in $PHOTON_BASE_DIR/chiN_story: checkpoints, config.json, results.json,
fig_headline.png, fig1_example.npz (drawn by scripts/make_fig1.py) and timing_cleo.json.
"""
import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STAGES = ["settings", "physics_fwm", "physics_sfg", "tiles", "representation", "datasets", "model",
          "training", "runs", "evaluation", "report", "figures", "export_example", "timing"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-timing", action="store_true", help="leave out the inference-time and FLOPs stage")
    args = parser.parse_args()
    for stage in STAGES:
        if stage == "timing" and args.skip_timing:
            continue
        importlib.import_module(f"photon.{stage}")          # every stage does its work on import


if __name__ == "__main__":
    main()
