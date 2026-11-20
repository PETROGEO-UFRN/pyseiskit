from enum import StrEnum

class DATASET_FILE_NAMES(StrEnum):
    # Whole line: 37824 traces x 1001 samples, dt 4 ms, 160 MB
    TAC_204RL239 = "tac-204RL239.su" 
    # one shot gather (from tac-204RL239.su): 96 traces x 1001 samples, dt 4 ms, 0.4 MB
    SHOT_50 = "shot50.su"  
    