"""Retain direction controls and update-scale effects without selecting models."""
import numpy as np
from depthresearch.h1 import normalize_gram, spectral_errors


def spectrum(full):
    full = np.asarray(full, dtype=float); blocks = full[1:, 1:]
    values = np.maximum(np.linalg.eigvalsh(blocks), 0); trace = values.sum()
    if trace <= 0 or not np.isfinite(full).all():
        raise ValueError('Invalid Gram spectrum.')
    shares = values / trace; positive = shares[shares > 0]
    diagonal = np.diag(np.diag(blocks))
    return {'effective_rank': float(np.exp(-np.sum(positive * np.log(positive)))),
            'leading_share': float(shares[-1]),
            'relative_eigengap': float((values[-1] - values[-2]) / max(values[-1], 1e-30)),
            'off_diagonal_frobenius_share': float(np.linalg.norm(blocks - diagonal) / np.linalg.norm(blocks)),
            'block_trace': float(trace), 'group0_trace_share': float(full[0, 0] / np.trace(full)),
            'eigenvalue_shares': shares.tolist()}


def gram(probe, record, destination, family, source, metric, magnitude):
    full = np.asarray(record['geometry'][f'{destination}_{family}_{source}'][metric][1])
    if magnitude == 'natural':
        norms = np.asarray(probe['direction_metadata'][source][str(record['direction_seed'])][family]['natural_norms']) / .1
        full = full * np.outer(norms, norms)
    elif magnitude != 'normalized':
        raise ValueError(magnitude)
    return full


def summarize(probes):
    rows = []
    for q in probes:
        for r in q['records']:
            for metric in ('common_metric_grams', 'native_metric_grams'):
                for magnitude in ('normalized', 'natural'):
                    cells = {}
                    for destination in (0, 1):
                        reference = gram(q, r, destination, 'native', destination, metric, magnitude)
                        for family in ('native', 'gradient', 'random0', 'random1'):
                            for source in ((0, 1) if family in ('native', 'gradient') else (0,)):
                                key = f'{destination}_{family}_{source}'
                                full = gram(q, r, destination, family, source, metric, magnitude)
                                cells[key] = {'spectrum': spectrum(full),
                                              'distance_from_native': spectral_errors(full[1:, 1:], reference[1:, 1:])}
                    effects = {}
                    for family in ('native', 'gradient', 'random0', 'random1'):
                        for source in ((0, 1) if family in ('native', 'gradient') else (0,)):
                            a = gram(q, r, 0, family, source, metric, magnitude)[1:, 1:]
                            b = gram(q, r, 1, family, source, metric, magnitude)[1:, 1:]
                            effects[f'{family}:{source}'] = spectral_errors(normalize_gram(b), normalize_gram(a))
                    rows.append({'depth': q['depth'], 'seed': q['seed'], 'step': q['step'], 'role': q['role'],
                                 'document_sha256': r['document']['sha256'], 'direction_seed': r['direction_seed'],
                                 'metric': metric, 'magnitude': magnitude, 'cells': cells, 'model_effect_at_fixed_direction': effects})
    return {'rows': rows,
            'limits': 'Common-metric, normalized rows isolate orientation comparisons. Native metrics also change with destination model. Natural gradient uses unit learning rate; natural random uses the saved raw random magnitude. Only native optimizer directions are candidate optimizer steps. Distances do not establish a functional regime change.'}
