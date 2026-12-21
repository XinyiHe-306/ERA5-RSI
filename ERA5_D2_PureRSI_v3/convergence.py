"""Deterministic, checkpointable validation-plateau control; no test-set input."""
import math


class PlateauControl:
    VERSION = 1

    def __init__(self, *, min_delta=5e-5, lr_patience=5, lr_factor=.5,
                 min_lr=1e-5, stop_patience=15, min_epochs=60,
                 initial_score=None, initial_epoch=0):
        if (not math.isfinite(min_delta) or min_delta < 0 or lr_patience < 1
                or not 0 < lr_factor < 1 or not math.isfinite(min_lr) or min_lr <= 0
                or stop_patience < 1 or min_epochs < 1):
            raise ValueError('Invalid plateau-control settings')
        if initial_score is not None and not math.isfinite(initial_score):
            raise ValueError('Initial validation score must be finite')
        self.settings = dict(min_delta=float(min_delta), lr_patience=int(lr_patience),
                             lr_factor=float(lr_factor), min_lr=float(min_lr),
                             stop_patience=int(stop_patience), min_epochs=int(min_epochs))
        self.best_significant = initial_score
        self.significant_epoch = int(initial_epoch)
        self.last_epoch = int(initial_epoch)
        self.bad_epochs = 0
        self.lr_bad_epochs = 0
        self.epochs_since_lr_drop = 0
        self.lr_reductions = 0

    def step(self, score, epoch, optimizer):
        if not math.isfinite(score) or epoch != self.last_epoch + 1:
            raise ValueError('Validation must be finite and epochs consecutive')
        self.last_epoch = epoch
        significant = (self.best_significant is None
                       or score < self.best_significant - self.settings['min_delta'])
        self.epochs_since_lr_drop += 1
        if significant:
            self.best_significant = float(score)
            self.significant_epoch = epoch
            self.bad_epochs = self.lr_bad_epochs = 0
        else:
            self.bad_epochs += 1
            self.lr_bad_epochs += 1
        reduced = False
        if self.lr_bad_epochs >= self.settings['lr_patience']:
            for group in optimizer.param_groups:
                old = group['lr']
                new = max(self.settings['min_lr'], old * self.settings['lr_factor'])
                # Never increase a learning rate restored below the floor.
                if new < old:
                    group['lr'] = new
                    reduced = True
            if reduced:
                self.lr_bad_epochs = 0
                self.epochs_since_lr_drop = 0
                self.lr_reductions += 1
        learning_rates = [float(group['lr']) for group in optimizer.param_groups]
        at_floor = all(lr <= self.settings['min_lr'] * (1 + 1e-12) for lr in learning_rates)
        stop = (epoch >= self.settings['min_epochs'] and at_floor
                and self.bad_epochs >= self.settings['stop_patience']
                and self.epochs_since_lr_drop >= self.settings['stop_patience'])
        return {'significant_improvement': significant, 'best_significant_mse': self.best_significant,
                'significant_epoch': self.significant_epoch, 'bad_epochs': self.bad_epochs,
                'lr_bad_epochs': self.lr_bad_epochs, 'epochs_since_lr_drop': self.epochs_since_lr_drop,
                'lr_reductions': self.lr_reductions, 'lr_reduced': reduced,
                'learning_rates_next_epoch': learning_rates, 'at_min_lr': at_floor,
                'plateau_criterion_met': bool(stop)}

    def state_dict(self):
        return {'version': self.VERSION, 'settings': self.settings.copy(),
                **{key: getattr(self, key) for key in [
                    'best_significant', 'significant_epoch', 'last_epoch', 'bad_epochs',
                    'lr_bad_epochs', 'epochs_since_lr_drop', 'lr_reductions']}}

    def load_state_dict(self, state):
        if state['version'] != self.VERSION or state['settings'] != self.settings:
            raise ValueError('Plateau-control policy changed while resuming')
        for key in ['best_significant', 'significant_epoch', 'last_epoch', 'bad_epochs',
                    'lr_bad_epochs', 'epochs_since_lr_drop', 'lr_reductions']:
            setattr(self, key, state[key])
