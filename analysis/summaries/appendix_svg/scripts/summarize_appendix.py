"""Appendix robustness rows and kappa-hierarchy exports on the SVG displays.

Contrast logic follows participant_architecture_checks.py (M1), condition_term_ablation.py (M5)
and colour_reliability_sensitivity.py (M2); their manifest checks assume the old CSV input, so
the contrasts are recomputed here from the same pointwise LOO and the same bootstrap.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from robustness_utils import bootstrap_totals, load_rows

R = Path(__file__).resolve().parents[1]
DATA = R / 'data/production_model_input_svg.csv'
PRIMARY = R / 'fits'
OUT = R / 'summaries/appendix'
FIXED = ('G-HO', 'I-HO', 'K-HO')
UPDATING = ('G-UPD-HO', 'I-UPD-HO', 'K-UPD-HO')


def participant_sum(rows, delta):
    return bootstrap_totals(rows.assign(delta=np.asarray(delta)).groupby('id').delta.sum())


def endpoint_benchmark():
    rows = load_rows(DATA, PRIMARY / 'summaries/corrected_inputs',
                     ('G-HO', 'I-HO', 'K-HO', 'K-HKO', 'G-UPD-HO', 'I-UPD-HO', 'K-UPD-HO', 'K-UPD-HKO'))
    out = []
    for regime, (g, i, k, ki) in {'fixed': ('G-HO', 'I-HO', 'K-HO', 'K-HKO'),
                                  'updating': ('G-UPD-HO', 'I-UPD-HO', 'K-UPD-HO', 'K-UPD-HKO')}.items():
        totals = rows.groupby('id', sort=True)[[g, i, k, ki]].sum()
        oracle = totals[[g, i]].max(axis=1)
        for label, left in (('Ki_minus_oracle', ki), ('K_minus_oracle', k)):
            out.append(dict(regime=regime, contrast=label, **bootstrap_totals(totals[left] - oracle)))
        out.append(dict(regime=regime, contrast='Ki_minus_K', **bootstrap_totals(totals[ki] - totals[k])))
    return pd.DataFrame(out)


def colour_075():
    rows = load_rows(DATA, R / 'nu075/summaries/corrected_inputs', ('K-HO', 'K-UPD-HO'))
    return pd.DataFrame([dict(colour_reliability=.75, contrast='K-UPD-HO minus K-HO',
                              **participant_sum(rows, rows['K-UPD-HO'] - rows['K-HO']))])


def no_condition_terms():
    rows = load_rows(DATA, R / 'no_cond/summaries/corrected_inputs', FIXED + UPDATING)
    out = []
    for endpoint, name in ((0, 'global'), (1, 'fully incremental')):
        deltas = []
        for regime, models in (('fixed', FIXED), ('updating', UPDATING)):
            delta = rows[models[2]] - rows[models[endpoint]]
            deltas.append(delta)
            out.append(dict(regime=regime, contrast=f'{models[2]} minus {models[endpoint]}',
                            **participant_sum(rows, delta)))
        out.append(dict(regime='average', contrast=f'plan-guided minus {name}',
                        **participant_sum(rows, (deltas[0] + deltas[1]) / 2)))
    for fixed, updating in zip(FIXED, UPDATING):
        out.append(dict(regime='updating minus fixed', contrast=f'{updating} minus {fixed}',
                        **participant_sum(rows, rows[updating] - rows[fixed])))
    return pd.DataFrame(out)


def load_module(relative):
    path = R / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kappa_hierarchy(out):
    out.mkdir(parents=True, exist_ok=True)
    pointwise = load_rows(DATA, PRIMARY / 'summaries/corrected_inputs', ('K-HO', 'K-HKO'))
    pointwise_path = out / 'pointwise_K-HO_K-HKO.csv'
    pointwise[['canonical_row_position', 'K-HO', 'K-HKO']].to_csv(pointwise_path, index=False)
    participants = load_module('analysis/exports/participant_predictions.py')
    participants.DATA, participants.ARTIFACT = DATA, PRIMARY / 'primary/K-HKO.nc'
    for attr in ('PARAMETER_OUTPUT', 'PREDICTION_OUTPUT', 'GAP_OUTPUT', 'POPULATION_OUTPUT',
                 'DEPENDENCE_OUTPUT'):
        setattr(participants, attr, out / getattr(participants, attr).name)
    participants.main()
    hierarchy = load_module('analysis/exports/kappa_hierarchy.py')
    hierarchy.DATA = DATA
    hierarchy.SHARED = hierarchy.JOINT = pointwise_path
    hierarchy.PARAMETERS = participants.PARAMETER_OUTPUT
    hierarchy.SHARED_MODEL, hierarchy.JOINT_MODEL = 'K-HO', 'K-HKO'
    with xr.open_dataset(PRIMARY / 'primary/K-HO.nc', group='posterior', engine='h5netcdf') as p:
        hierarchy.SHARED_KAPPA = float(p.kappa.values.mean())
    for attr in ('PARTICIPANT_OUTPUT', 'OUTCOME_OUTPUT', 'CORRELATION_OUTPUT'):
        setattr(hierarchy, attr, out / getattr(hierarchy, attr).name)
    hierarchy.main()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (('endpoint_benchmark', endpoint_benchmark()), ('colour_reliability_075', colour_075()),
                        ('no_condition_terms', no_condition_terms())):
        table.to_csv(OUT / f'{name}.csv', index=False)
        print(name, table[['contrast', 'estimate_elpd', 'credible_lower_95', 'credible_upper_95']]
              .assign(regime=table.get('regime')).to_string(index=False), sep='\n')
    diagnostics = pd.concat([pd.read_csv(p) for d in ('nu075', 'no_cond', 'fits')
                             for p in sorted((R / d / 'summaries/corrected_inputs').glob('*_diagnostics.csv'))
                             if not p.name.endswith('parameter_diagnostics.csv')]).dropna(subset=['model'])
    diagnostics.to_csv(OUT / 'diagnostics.csv', index=False)
    print(diagnostics[['model', 'artifact_role', 'colour_reliability', 'drop_condition_terms', 'elpd_loo',
                       'divergences', 'max_rhat', 'min_bulk_ess', 'max_pareto_k', 'sampler_gate_pass']].to_string(index=False))
    kappa_hierarchy(OUT / 'kappa_hierarchy')


if __name__ == '__main__':
    main()
