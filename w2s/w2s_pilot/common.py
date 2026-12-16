from w2s.w2s_delta.common import CACHE, ROOT, RUN as SOURCE

NAME = 'w2s_pilot_vllm_20261216_r03'
MERGED = CACHE/'merged_r02'
RUN = ROOT/'runs'/NAME
TMP = ROOT/'tmp'/NAME
R02 = SOURCE
R02_SHA = '651c74d86a8f1318e0c713d3c95ccd78334bc792'
SEED = 20261216
ARMS = ('S0', 'D', 'CR', 'CA')
JOBS = ('eval_S0', 'eval_D', 'eval_CR', 'eval_CA', 'pilot_A', 'pilot_B',
        'pilot_C_CR', 'pilot_C_D', 'pilot_C_S0', 'pilot_C_CA', 'eval_W0', 'eval_Wp')
PANELS = {'dev': (256, 8192, 1), 'math500': (500, 8192, 1), 'aime24': (30, 15360, 2),
          'aime25': (30, 15360, 2), 'human': (164, 4096, 1)}


def stop(run=RUN):
    if (run/'STOP').exists():
        raise InterruptedError('Pilot STOP requested')
