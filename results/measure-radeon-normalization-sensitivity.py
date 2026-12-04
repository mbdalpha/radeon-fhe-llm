"""Measure plaintext sensitivity of the exact fitted normalization used in two Radeon traces."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import struct

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval


def read_vectors(path, expected_digest):
    with path.open('rb') as file:
        digest = file_digest(file, 'sha256').hexdigest()
        if digest != expected_digest:
            raise ValueError(f'{path.name} differs from the device fixture')
        file.seek(0)
        tag, width, hidden, sequences, steps = struct.unpack('<4s4I', file.read(20))
        if (tag, width, hidden, sequences, steps) != (b'RCB1', 1024, 4096, 2, 5):
            raise ValueError('unexpected fixture layout')
        specs = []
        for _ in range(2):
            count, lower, upper = struct.unpack('<Idd', file.read(20))
            specs.append((count, lower, upper))
            file.seek(8*count, 1)
        file.seek(16*width*width, 1)
        time_gain = np.frombuffer(file.read(8*width), dtype='<f8')
        file.seek(8*(7*width + 3*width*hidden), 1)
        channel_gain = np.frombuffer(file.read(8*width), dtype='<f8')
        file.seek(56*hidden, 1)
        samples = np.frombuffer(file.read(2*6*8*width), dtype='<f8').reshape((2,6,width))
        return specs, (time_gain, channel_gain), samples


def size(x):
    return float(np.max(np.abs(x)))


def sensitivity(x, gain, fit, spec, h):
    a, bias = fit['amplitude'], fit['bias']
    coeffs = np.array(fit['coefficients'])
    scale = x.size*a*a
    _, lower, upper = spec
    if abs(bias - ((1e-5 - lower)*scale-1)) > 1e-12 or not (scale*(upper-lower) <= 2+1e-12):
        raise ValueError('fit does not match the evaluator normalization domain')
    if not fit['fits'] or len(coeffs) != 32:
        raise ValueError('fixture does not use the fitted degree-31 circuit')

    def f(values):
        s = a*a * np.sum(values*values) + bias
        return a * values*gain * chebval(s, coeffs)

    s = a*a * float(x @ x) + bias
    p, dp = chebval(s, coeffs), chebval(s, chebder(coeffs))
    diagonal = a * gain * p
    common = 2*a**3 * dp*(x*gain)
    row_abs_sums = np.abs(common)*(float(np.sum(np.abs(x)))-np.abs(x)) + np.abs(diagonal+common*x)
    worst = int(np.argmax(row_abs_sums))
    row = common[worst] * x
    row[worst] += diagonal[worst]

    # Every perturbed polynomial input lies within this complex disk.
    radius = a*a*(2*h*float(np.sum(np.abs(x)))+x.size*h*h)
    derivative = coeffs
    poly_change = 0.0
    for degree in range(1, len(coeffs)):
        derivative = chebder(derivative)
        poly_change += abs(chebval(s, derivative))*radius**degree/math.factorial(degree)
    bound = abs(a)*(size(gain)*h*(abs(p)+poly_change) + size(x*gain)*poly_change)

    # Construct bounded directions that stress the most sensitive output row.
    reference = f(x)
    real_change = size(f(x + h*np.sign(row)) - reference)
    imaginary_change = size(f(x + 1j*h*np.sign(row)) - reference)
    uncoupled_change = size(f(x + h*np.eye(1, x.size, worst).ravel()) - reference)
    assert max(real_change, imaginary_change, uncoupled_change) <= bound*(1+1e-6)
    return {
        'input_max_absolute': size(x),
        'normalization_max_absolute': size(reference),
        'measured_input_difference': h,
        'fitted_polynomial_input': s,
        'first_order_worst_direction_amplification': float(row_abs_sums[worst]),
        'constructed_real_output_difference': real_change,
        'constructed_imaginary_output_difference': imaginary_change,
        'constructed_single_coordinate_output_difference': uncoupled_change,
        'conditional_complex_perturbation_bound': float(bound),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fixture-directory', 'fits', 'channel-trace', 'time-trace', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    fits = {(f['block'], f['site']): f for f in json.loads(args.fits.read_text())}
    measurements = []
    cases = (
        (15, 1, 'channel', args.channel_trace, 'pbd430a-block-15.bin', 3, 4),
        (16, 0, 'time', args.time_trace, 'pbd430a-block-16.bin', 0, 1),
    )
    for block, site_index, site, report_path, filename, input_index, reference_index in cases:
        trace = json.loads(report_path.read_text())
        specs, gains, samples = read_vectors(args.fixture_directory / filename, trace['fixture_sha256'][block - 15])
        fit = fits[block - 15, site]
        for position, sample in enumerate(samples, 1):
            checkpoints = {stage['Stage']: stage for stage in trace['differences']
                           if stage['Block'] == block and stage['Position'] == position}
            x = sample[input_index]
            h = checkpoints[f'{site} normalization input']['ExpandedMagnitude']
            measured = checkpoints[f'{site} normalization output']['ExpandedMagnitude']
            a, bias = fit['amplitude'], fit['bias']
            baseline = a*x*gains[site_index]*chebval(a*a*(x@x)+bias, fit['coefficients'])
            fixture_error = size(baseline-sample[reference_index])
            measurements.append({
                'block': block, 'position': position, 'site': site,
                'fixture_sha256': trace['fixture_sha256'][block - 15],
                'fitted_plaintext_reference_error': fixture_error,
                'measured_output_difference': measured,
                **sensitivity(x,gains[site_index],fit,specs[site_index],h),
            })
    result = {
        'scope': 'Float64 perturbations of the trained reference vectors at the exact fitted CKKS normalization. Inputs have the same maximum coordinate perturbation as the encrypted trace. Constructed directions are not the encrypted trace perturbations.',
        'intermediate_gate': 2e-5, 'cases': measurements,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
