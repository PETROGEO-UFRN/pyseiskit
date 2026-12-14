import pyseiskit as pyseiskit


from ..main.getDatasetFilePath import getDatasetFilePath
from .gainCasesFactories import (
	getTPOWCases,
    getGPOWCases,
    getEPOWCases,
    getAGCCases,
    getGAGCCases,
)
from .normalizationCasesFactories import (
	getMaxNormalizationCases,
	getRMSNormalizationCases,
	getMedianNormalizationCases,
	getBalanceMedianNormalizationCases,
)
from .clipCasesFactories import (
	getPercentileClipCases,
	getAbsoluteClipCases,
	getAsymmetricClipCases,
)
from .fkCasesFactories import (
	getFKSpectrumCases,
	getFKInverseCases,
	getFKDipFilterCases,
	getFKMuteCases,
	getFKTaperedMuteCases,
)
from .velocityModelCasesFactories import (
	getMovingAverageSmoothingCases,
)
from .sourceDataCasesFactories import (
	getRescaleDataForWiggleCases,
	getWiggleLinesDataCases,
	getWigglePatchesDataCases,
)
from .applyGainsCasesFactories import (
	getApplyGainsCases,
)
from .stackCasesFactories import (
	getStackAdjacentTracesCases,
)
from .muteCasesFactories import (
	getMuteAboveCases,
	getMuteBelowCases,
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
	*getMaxNormalizationCases(),
	*getRMSNormalizationCases(),
	*getMedianNormalizationCases(),
	*getBalanceMedianNormalizationCases(),

    # *** Clip Cases
	*getPercentileClipCases(),
	*getAbsoluteClipCases(),
	*getAsymmetricClipCases(),

    # *** FK Cases
	*getFKSpectrumCases(),
	*getFKInverseCases(),
	*getFKDipFilterCases(),
	*getFKMuteCases(),
	*getFKTaperedMuteCases(),

    # *** Velocity Model Cases (SU: the velocityModel demo's suconv + sumix box mean)
	*getMovingAverageSmoothingCases(),

    # *** sourceData Cases (SU: supswigb draws the wiggles itself, the closest work)
	*getRescaleDataForWiggleCases(),
	*getWiggleLinesDataCases(),
	*getWigglePatchesDataCases(),

    # *** applyGains Cases (SU: one sugain call with several gains)
	*getApplyGainsCases(),

    # *** Stack Cases (SU: sustack)
	*getStackAdjacentTracesCases(),

    # *** Mute Cases (SU: sumute)
	*getMuteAboveCases(),
	*getMuteBelowCases(),
]
