"""Declared arithmetic estimates. Measured job time remains the primary cost."""


def forward_cost(config):
    l, d, t, v = (config[k] for k in ('layers', 'width', 'context', 'vocab'))
    heads = config['heads']
    return {'matmul_per_token': 24*l*d*d+4*l*t*d+2*d*v,
            'other_per_token': 64*l*d+8*d+5*l*heads*t+5*v}


def training_cost(config, parameters, steps, world, evaluation_tokens):
    cost = forward_cost(config)
    tokens = steps*config['batch']*config['context']*world
    train_matmul = 3*cost['matmul_per_token']*tokens
    train_other = 3*cost['other_per_token']*tokens
    optimizer = 15*parameters*steps*world
    evaluation = (cost['matmul_per_token']+cost['other_per_token'])*evaluation_tokens
    return {'training_matmul': train_matmul, 'training_other_approximation': train_other,
            'adamw_approximation': optimizer, 'evaluation_approximation': evaluation,
            'total_estimated': train_matmul+train_other+optimizer+evaluation}


def probe_cost(config, parameters, batch, documents, scales=3, fisher_draws=4):
    l, d, t, v = (config[k] for k in ('layers', 'width', 'context', 'vocab'))
    groups, tokens = l+1, batch*t
    cost = forward_cost(config)
    forward = tokens*sum(cost.values())
    # Actual candidate step: forward plus backward; Fisher controls reuse one
    # forward graph for four backwards. Backward is approximated as 2 forwards.
    directions = 3*forward+15*parameters
    sharpness = (1+2*fisher_draws)*forward
    # Shared-norm readouts add L output projections to the ordinary forward.
    readouts = documents*(forward+2*tokens*l*d*v)
    perturbations = documents*(1+2*scales*groups)*forward
    gram = documents*scales*tokens*v*(2*groups*groups+8*groups+1)
    covariance = documents*2*tokens*l*l
    # Gram formation followed by a rough symmetric eigensolver cost.
    shapes = [(v, d), (t, d)]+[(3*d, d), (d, d), (4*d, d), (d, 4*d)]*l
    spectra = sum(2*max(m, n)*min(m, n)**2+9*min(m, n)**3 for m, n in shapes)
    components = {'candidate_update': directions, 'sharpness_control': sharpness,
                  'readouts': readouts, 'finite_differences': perturbations,
                  'function_gram': gram, 'readout_covariance': covariance,
                  'weight_spectra_approximation': spectra}
    components['total_estimated'] = sum(components.values())
    return components
