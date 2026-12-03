"""Discrete penalty schedules used by the BiLevel ablations."""

import math

FIELDS = ("rho_schedule", "rho_warmup", "rho_max", "rho_reverse")

def validate(config):
    shape = config['rho_schedule']
    if shape not in ('constant', 'S1', 'S2', 'S3'):
        raise ValueError('Unknown schedule: ' + str(shape))
    warmup, maximum = config['rho_warmup'], config['rho_max']
    if not math.isfinite(warmup) or not 0 <= warmup < .75:
        raise ValueError('Warmup must be finite and in [0, .75)')
    if maximum is None or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('rho_max must be finite and positive')
    if not isinstance(config['rho_reverse'], bool):
        raise ValueError('rho_reverse must be boolean')

def sequence(config, total_steps):
    validate(config)
    assert total_steps > 0
    shape, w, maximum = (config[k] for k in FIELDS[:3])
    values = []
    for i in range(total_steps):
        tau = i / total_steps
        if shape == 'constant':
            weight = maximum
        elif tau < w:
            weight = 0.
        elif shape == 'S1' or tau >= .75:
            weight = maximum
        elif shape == 'S2':
            weight = maximum * (tau - w) / (.75 - w)
        else:
            weight = maximum * (.25 if tau < (w + .75) / 2 else .5)
        values.append(weight)
    return tuple(reversed(values)) if config['rho_reverse'] else tuple(values)

def variant_sequence(config, total_steps):
    """Freeze exact integer-T and phase endpoints before any measurements."""
    from fractions import Fraction
    weights = sequence(config, total_steps)
    variant = config.get('variant', 'reference')
    visual = sequence(dict(config, rho_warmup=config['rho_warmup']/2), total_steps) if variant == 'visual_early' else weights
    w, hold = Fraction(str(config['rho_warmup'])), Fraction(3, 4)
    rows = []
    for i, weight in enumerate(weights):
        tau = Fraction(i, total_steps)
        power = 1 if variant == 'linear_then_squared' and w <= tau < hold else 2
        steps = config['inner_steps']
        if variant == 'ramp_inner_T':
            steps = 1 if tau < w else (steps if tau >= hold else 1 + int((steps-1)*(tau-w)/(hold-w)))
        rows.append(dict(rho=dict(audio=weight, visual=visual[i]), T=steps, power=power))
    return rows
