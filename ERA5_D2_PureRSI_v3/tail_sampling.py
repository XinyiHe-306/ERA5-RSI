"""Training-only wind thresholds and reproducible event-balanced sampling."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from torch.utils.data import Sampler
from split_data import load_split, digest


def event_groups(extreme, times):
    """Consecutive above-threshold TRAIN hours; never bridge a holdout/gap."""
    rows = np.flatnonzero(extreme)
    if not len(rows):
        raise ValueError('No extreme training hours; cannot balance events')
    cut = (np.diff(rows) != 1) | (np.diff(times[rows]) != np.timedelta64(1, 'h'))
    groups = np.split(rows, np.flatnonzero(cut) + 1)
    return np.concatenate(groups), np.r_[0, np.cumsum([len(g) for g in groups])]


def fetch_wind(arrays, rows, u, v):
    ends = np.cumsum([len(a) for a in arrays])
    values = []
    for row in rows:
        part = int(np.searchsorted(ends, row, side='right'))
        local = int(row) - (int(ends[part-1]) if part else 0)
        field = arrays[part][local]
        speed = np.hypot(field[u], field[v]).astype(np.float32)
        if not np.isfinite(speed).all():
            raise ValueError('Nonfinite wind in training data')
        values.append(speed)
    return np.stack(values)


def load_tail(cache, split_dir, output, allow_smoke=False):
    loaded = load_split(cache, split_dir, allow_smoke)
    plan = json.loads((output / 'tail_manifest.json').read_text())
    if plan['split_identity'] != loaded[-1] or plan['artifact_sha256'] != digest(output / 'tail.npz'):
        raise ValueError('Tail artifact does not match split/checksum')
    with np.load(output / 'tail.npz', allow_pickle=False) as artifact:
        data = {k: artifact[k] for k in artifact.files}
    train_times = loaded[2][loaded[3]]
    months = train_times.astype('datetime64[M]').astype(int) % 12
    extreme = data['score'] > data['score_p95'][months]
    members, offsets = event_groups(extreme, train_times)
    if (not np.array_equal(data['train_rows'], loaded[3])
            or not np.array_equal(data['members'], members)
            or not np.array_equal(data['offsets'], offsets)):
        raise ValueError('Invalid tail training rows or event mapping')
    return data, digest(output / 'tail_manifest.json'), plan


def prepare_tail(cache, split_dir, output, allow_smoke=False):
    if output.exists():
        _, identity, _ = load_tail(cache, split_dir, output, allow_smoke)
        print('Verified existing tail artifact:', identity, flush=True)
        return
    manifest, arrays, times, train, _, _, _, identity = load_split(cache, split_dir, allow_smoke)
    names = manifest['channel_names']; u, v = names.index('u10'), names.index('v10')
    months = times[train].astype('datetime64[M]').astype(int) % 12
    score = np.empty(len(train), dtype=np.float32)
    score_p95 = np.full(12, np.nan, dtype=np.float32)
    grid_p95 = np.full((12, 45, 57), np.nan, dtype=np.float32)
    counts = {}
    for month in range(12):
        positions = np.flatnonzero(months == month)
        if not len(positions):
            if not allow_smoke:
                raise ValueError(f'Month {month+1} has no training data')
            continue
        # One month at a time keeps peak memory bounded; never fetch val rows.
        wind = np.concatenate([fetch_wind(arrays, train[chunk], u, v)
                               for chunk in np.array_split(positions, math.ceil(len(positions)/64))])
        score[positions] = np.quantile(wind.reshape(len(wind), -1), .99, axis=1, method='linear')
        score_p95[month] = np.quantile(score[positions], .95, method='linear')
        grid_p95[month] = np.quantile(wind, .95, axis=0, method='linear')
        counts[str(month+1)] = len(positions)
        print(f'Tail preparation month={month+1} train_hours={len(positions)}', flush=True)
    extreme = score > score_p95[months]
    members, offsets = event_groups(extreme, times[train])
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'tail.npz', train_rows=train, score=score, score_p95=score_p95,
                        grid_p95=grid_p95, members=members, offsets=offsets)
    plan = {'version': 'wind_event_balanced_v1', 'split_identity': identity,
            'score': 'per-hour spatial P99 of physical u10/v10 wind speed; unweighted grid quantile',
            'extreme_hour': 'score > monthly P95 of training-hour scores',
            'event': 'consecutive above-threshold training hours; split at any timestamp gap',
            'evaluation_threshold': 'monthly per-grid physical wind speed P95 from training only',
            'training_hours': len(train), 'extreme_hours': int(extreme.sum()),
            'events': len(offsets)-1, 'month_train_hours': counts,
            'validation_fields_read': False, 'artifact_sha256': digest(output / 'tail.npz')}
    (output / 'tail_manifest.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(plan, indent=2), flush=True)


class EventBalancedSampler(Sampler):
    def __init__(self, size, members, offsets, seed=42, replicas=1, rank=0, tail_fraction=.5):
        self.size, self.members, self.offsets = size, np.asarray(members), np.asarray(offsets)
        self.seed, self.replicas, self.rank = seed, replicas, rank
        self.tail_fraction, self.epoch = tail_fraction, 0
        if (size < 1 or replicas < 1 or not 0 <= rank < replicas or not 0 <= tail_fraction <= 1
                or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(members)
                or np.any(np.diff(offsets) <= 0) or np.any((self.members < 0) | (self.members >= size))):
            raise ValueError('Invalid balanced sampler')
        self.num_samples = math.ceil(size / replicas)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def global_draw(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, 614]))
        count = self.num_samples * self.replicas
        tail_count = int(np.floor(count * self.tail_fraction + .5))
        regular = rng.integers(0, self.size, count - tail_count)
        events = rng.integers(0, len(self.offsets)-1, tail_count)
        positions = self.offsets[events] + (rng.random(tail_count) * np.diff(self.offsets)[events]).astype(int)
        selected = np.r_[regular, self.members[positions]]
        source = np.r_[np.zeros(len(regular), dtype=bool), np.ones(tail_count, dtype=bool)]
        order = rng.permutation(count)
        return selected[order], source[order]

    def __iter__(self):
        selected, _ = self.global_draw()
        return iter(selected[self.rank::self.replicas].tolist())

    def __len__(self):
        return self.num_samples

    def audit(self):
        rows, source = self.global_draw()
        is_extreme = np.zeros(self.size, dtype=bool); is_extreme[self.members] = True
        return {'draws_global': len(rows), 'event_branch_draws': int(source.sum()),
                'actual_extreme_draws': int(is_extreme[rows].sum()), 'unique_train_hours': int(len(np.unique(rows))),
                'draw_sha256': __import__('hashlib').sha256(rows.astype('<i8').tobytes()).hexdigest()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for flag in ('cache', 'split-dir', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--allow-smoke', action='store_true')
    a = parser.parse_args()
    prepare_tail(a.cache, a.split_dir, a.output, a.allow_smoke)
