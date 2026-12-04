from enum import StrEnum

class DATASET_FILE_NAMES(StrEnum):
    # Whole line: 37824 traces x 1001 samples, dt 4 ms, 160 MB
    TAC_204RL239 = "tac-204RL239.su" 
    # one shot gather (from tac-204RL239.su): 96 traces x 1001 samples, dt 4 ms, 0.4 MB
    SHOT_50 = "shot50.su"  
    # 2D velocity model: 801 traces x 441 samples, dt 5 ms in the headers, 1.6 MB
    MOD_PGC_TO_VEL2 = "modPGCto_vel2_5x5_topoElev_verror.su"
    