"""Optional current-process titles; display failures must never interrupt RL."""
import os
import sys


class ProcessProgress:
    def __init__(self, method, budget, setter=None):
        self.original_argv = tuple(sys.argv)
        self.method = method if method in ('grpo', 'random', 'entropy', 'utility') else 'rl'
        self.budget = budget
        self.last_title = None
        if setter is None:
            try:
                # Preserve /proc/PID/environ for admission/provenance inspection.
                os.environ['SPT_NOENV'] = '1'
                from setproctitle import setproctitle
                setter = setproctitle
            except Exception:
                pass
        self.setter = setter

    @property
    def enabled(self):
        return self.setter is not None

    def update(self, state):
        if self.setter is None:
            return
        try:
            tokens, budget = state.get('rollout_tokens', 0), self.budget
            if type(tokens) is not int or type(budget) is not int or not 0 <= tokens <= budget or budget <= 0:
                return
            status, phase = state.get('status'), state.get('phase')
            counts = str(tokens) + '/' + str(budget)
            if phase in ('development_evaluation', 'final_sealed_test') and status not in ('completed', 'failed', 'loading'):
                done, total = state.get('evaluation_processed'), state.get('evaluation_target')
                if type(done) is int and type(total) is int and 0 <= done <= total and total > 0:
                    counts = str(done) + '/' + str(total)
            stage = {'loading': 'load ', 'completed': 'done ', 'failed': 'failed '}.get(status, '')
            title = 'W2S:' + self.method + ' ' + stage + counts
            title = title[:100]
            if title != self.last_title:
                self.setter(title)
                self.last_title = title
        except Exception:
            # A cosmetic optional dependency cannot change experiment success.
            self.setter = None
