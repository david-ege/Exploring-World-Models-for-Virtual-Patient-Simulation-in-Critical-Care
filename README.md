### This is the repository for the master's thesis ,'Exploring World Models for Virtual Patient Simulation in Critical Care' by David Egelhofer, which was completed at [CosyBio](https://www.cosy.bio/), the Institute for Computational Systems Biomedicine at the University of Hamburg.

The repository contains all the relevant scripts used to train and evaluate the machine learning models that form part of the created world model. However, it does not include the raw data, model weights or Jupyter cell outputs that might reveal sensitive patient information.
Recreation requires access to the [HiRID dataset](https://hirid.intensivecare.ai/) as well as the preprocessing pipeline introduced in the accompanying [Benchmark paper](https://arxiv.org/abs/2111.08536).

//TODO//
Recreational steps:
  1. Run data preprocessing
  2. Run data scaling
  3. Train world model, python training/train_predictor.py
  4. Train classifier
  5. Train iql model,
  6. Evaluation
  7. ...
