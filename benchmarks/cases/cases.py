import pyseiskit as pyseiskit


from ..main.getDatasetFilePath import getDatasetFilePath
from .gainCasesFactories import (
	getTPOWCases,
    getGPOWCases,
    getEPOWCases,
    getAGCCases,
    getGAGCCases,
)

 # the SU pipe that gives the same result, read from stdin


CASES = [
	# *** Gain Cases
	*getTPOWCases(),
	*getGPOWCases(),
	*getEPOWCases(),
	*getAGCCases(),
	*getGAGCCases(),

    # *** Normalization Cases
	# todo: implement

    # *** Clip Cases
	# todo: implement

    # *** FK Cases
	# todo: implement

    # *** Velocity Model Cases (have real equivalent su pipe to compare?) 
	# todo: implement

    # *** sourceData (have real equivalent su pipe to compare?) 
	# todo: implement
]
