# GTN-Bench

Open synthetic benchmark for U.S. pharmaceutical gross-to-net (GTN) claim validation, with an
evidence-reconciled hybrid detector. All data are synthetic.

Channels: wholesaler chargebacks, Medicaid utilization with 340B duplicate-discount risk, commercial formulary rebates.
Nine labelled error types; seven explicit master-data-quality parameters.

## Reproduce the paper
    pip install -r requirements.txt
    python run_experiments.py main      # ~13 min on 2 cores
    python run_experiments.py noise     # ~4 min
    python run_experiments.py evidence  # ~8 min
    python make_tables.py && python make_figures.py

## Use the generator
    from gtnbench.generate import Config, generate
    d = generate(Config(seed=0, roster_late_load=0.16))
    d["chargebacks"].head()

License: MIT
