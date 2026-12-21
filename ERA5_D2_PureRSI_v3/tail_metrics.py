"""Wind diagnostics on the original, unsampled validation distribution."""
import numpy as np


class WindMetrics:
    def __init__(self, mean, std, grid_p95, lat):
        self.mean = np.asarray(mean)[40:42][None, :, None, None]
        self.std = np.asarray(std)[40:42][None, :, None, None]
        self.threshold = grid_p95
        self.area = np.cos(np.deg2rad(lat)).astype(np.float64)[None, :, None]
        self.sums = {key: 0.0 for key in ('extreme_n', 'extreme_d', 'normal_n', 'normal_d',
                                         'peak_absolute', 'peak_bias', 'hours', 'extreme_cells')}

    def update(self, pred, target, valid, hidden, months, full=False):
        p = pred[:, 40:42].detach().cpu().numpy() * self.std + self.mean
        t = target[:, 40:42].detach().cpu().numpy() * self.std + self.mean
        mask = valid[:, 40:42].all(1)
        if not full:
            mask = mask & hidden[:, 40:42].all(1)
        mask = mask.detach().cpu().numpy()
        speed = np.hypot(t[:, 0], t[:, 1])
        prediction = np.hypot(p[:, 0], p[:, 1])
        thresholds = self.threshold[months]
        if not np.isfinite(thresholds).all():
            raise ValueError('Validation month lacks training-only wind thresholds')
        extreme = mask & (speed > thresholds)
        error = ((p.astype(np.float64) - t) ** 2).sum(1)
        for name, selected in (('extreme', extreme), ('normal', mask & ~extreme)):
            weights = selected * self.area
            self.sums[name+'_n'] += float((error * weights).sum())
            self.sums[name+'_d'] += float(weights.sum())
        self.sums['extreme_cells'] += int(extreme.sum())
        # Compare both maxima over the SAME entire hidden wind domain, for hours
        # containing at least one extreme target grid cell.
        for i in np.flatnonzero(extreme.reshape(len(extreme), -1).any(1)):
            delta = float(prediction[i][mask[i]].max() - speed[i][mask[i]].max())
            self.sums['peak_absolute'] += abs(delta)
            self.sums['peak_bias'] += delta
            self.sums['hours'] += 1

    def result(self):
        s = self.sums
        return {'extreme_vector_rmse_m_s': (s['extreme_n']/s['extreme_d'])**.5 if s['extreme_d'] else None,
                'normal_vector_rmse_m_s': (s['normal_n']/s['normal_d'])**.5 if s['normal_d'] else None,
                'extreme_peak_mae_m_s': s['peak_absolute']/s['hours'] if s['hours'] else None,
                'extreme_peak_bias_m_s': s['peak_bias']/s['hours'] if s['hours'] else None,
                'extreme_grid_cells': int(s['extreme_cells']), 'extreme_peak_hours': int(s['hours'])}
