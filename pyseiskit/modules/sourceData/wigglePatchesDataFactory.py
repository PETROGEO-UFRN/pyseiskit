import numpy as np
from numpy import typing as np_types

from .WiggleCoordinatesType import WiggleCoordinatesType
from ..native import kernels, getTraceLayout

def wigglePatchesDataFactory(
    data: np_types.NDArray,
    offsetPosition: np_types.NDArray,
    timeSampleInstants: np_types.NDArray,
    fillMode: str = "positive"
) -> WiggleCoordinatesType:
    """
    Generates polygon coordinates for rendering filled wiggle lobes.
    
    Uses flat 1D vectorization across the entire seismic dataset simultaneously.
    """
    if fillMode not in ["positive", "negative"]:
        raise ValueError("fillMode must be 'positive' or 'negative'")

    numTraces = data.shape[1]

    layout = getTraceLayout(data)
    if (
        layout is not None
        and data.shape[0] > 0
        and __isFloat64Vector(timeSampleInstants, data.shape[0])
        and __isFloat64Vector(offsetPosition, None)
        and len(offsetPosition) >= numTraces
    ):
        # *** float32 gathers: each polygon built in its order, in parallel
        return __buildPatchesNatively(data, offsetPosition, timeSampleInstants, fillMode, layout)

    if fillMode == "positive":
        workingData = data
    else:
        workingData = -data

    if workingData.ndim == 2 and workingData.shape[0] > 0:
        return __buildPatchesInOrder(workingData, offsetPosition, timeSampleInstants, fillMode)
    return __buildPatchesBySorting(workingData, offsetPosition, timeSampleInstants, fillMode, numTraces)


def __isFloat64Vector(values, length) -> bool:
    return (
        type(values) is np.ndarray
        and values.ndim == 1
        and values.dtype == np.float64
        and values.flags.c_contiguous
        and (length is None or len(values) == length)
    )


def __buildPatchesNatively(data, offsetPosition, timeSampleInstants, fillMode, layout) -> WiggleCoordinatesType:
    numberSamples, numTraces = data.shape
    negate = fillMode != "positive"
    pointsPerTrace = np.empty(numTraces, dtype=np.int64)
    kernels.wigglePatchesCount(data, numberSamples, numTraces, layout, negate, pointsPerTrace)
    firstPoints = np.cumsum(pointsPerTrace) - pointsPerTrace
    totalPoints = int(pointsPerTrace.sum())
    polygonAmplitudes = np.empty(2 * totalPoints, dtype=np.float64)
    polygonTimes = np.empty(2 * totalPoints, dtype=np.float64)
    kernels.wigglePatchesFill(
        data, numberSamples, numTraces, layout, negate, timeSampleInstants, offsetPosition,
        pointsPerTrace, firstPoints, polygonAmplitudes, polygonTimes
    )
    splitIndices = np.cumsum(2 * pointsPerTrace)[:-1]
    return {
        "amplitudeCoordinates": np.split(polygonAmplitudes, splitIndices),
        "timeCoordinates": np.split(polygonTimes, splitIndices)
    }


def __buildPatchesInOrder(workingData, offsetPosition, timeSampleInstants, fillMode) -> WiggleCoordinatesType:
    # *** The same points and values as the sorted version below, laid out directly in its
    # *** order: per trace, the baseline forward through the points (a sample's point, then the
    # *** zero crossing after it), then the wiggle backward. No global sort.
    numberSamples, numTraces = workingData.shape
    times2D = np.broadcast_to(timeSampleInstants[:, None], workingData.shape).astype(float)
    currentAmplitudes = workingData[:-1, :]
    nextAmplitudes = workingData[1:, :]
    activeMask = workingData >= 0
    crossingMask = ((currentAmplitudes < 0) & (nextAmplitudes > 0)) | ((currentAmplitudes > 0) & (nextAmplitudes < 0))

    # *** the crossing times with the same operations, element for element
    crossingCurrentAmplitudes = currentAmplitudes[crossingMask]
    amplitudeDifferences = nextAmplitudes[crossingMask] - crossingCurrentAmplitudes
    safeAmplitudeDifferences = np.where(amplitudeDifferences == 0, 1e-10, amplitudeDifferences)
    crossingCurrentTimes = times2D[:-1, :][crossingMask]
    crossingTimesFlat = crossingCurrentTimes + (times2D[1:, :][crossingMask] - crossingCurrentTimes) * (0 - crossingCurrentAmplitudes) / safeAmplitudeDifferences
    # *** the types the concatenations of active and crossing points gave
    amplitudeType = np.result_type(workingData.dtype, crossingTimesFlat.dtype)
    timeType = np.result_type(times2D.dtype, crossingTimesFlat.dtype)

    # *** slots in each trace's order: slot 2r is sample r, slot 2r + 1 the crossing after it
    slotsPerTrace = 2 * numberSamples - 1
    usedSlots = np.zeros((numTraces, slotsPerTrace), dtype=bool)
    usedSlots[:, 0::2] = activeMask.T
    usedSlots[:, 1::2] = crossingMask.T
    pointTraces, pointSlots = np.nonzero(usedSlots)
    pointRows = pointSlots // 2
    isCrossing = (pointSlots % 2).astype(bool)

    pointAmplitudes = np.zeros(len(pointSlots), dtype=amplitudeType)  # crossings are at 0
    pointTimes = np.empty(len(pointSlots), dtype=timeType)
    isActive = ~isCrossing
    pointAmplitudes[isActive] = workingData[pointRows[isActive], pointTraces[isActive]]
    pointTimes[isActive] = times2D[pointRows[isActive], pointTraces[isActive]]
    crossingTimeGrid = np.zeros(crossingMask.shape, dtype=crossingTimesFlat.dtype)
    crossingTimeGrid[crossingMask] = crossingTimesFlat
    pointTimes[isCrossing] = crossingTimeGrid[pointRows[isCrossing], pointTraces[isCrossing]]

    # Forward path (baseline) and backward path (wiggles)
    baselineAmplitudes = offsetPosition[pointTraces]
    if fillMode == "positive":
        backwardAmplitudes = offsetPosition[pointTraces] + pointAmplitudes
    else:
        backwardAmplitudes = offsetPosition[pointTraces] - pointAmplitudes

    # *** each trace's polygon: its points forward, then backward
    pointsPerTrace = np.bincount(pointTraces, minlength=numTraces)
    firstPoints = np.cumsum(pointsPerTrace) - pointsPerTrace
    pointInTrace = np.arange(len(pointTraces)) - firstPoints[pointTraces]
    forwardPositions = 2 * firstPoints[pointTraces] + pointInTrace
    backwardPositions = 2 * firstPoints[pointTraces] + 2 * pointsPerTrace[pointTraces] - 1 - pointInTrace

    polygonAmplitudes = np.empty(2 * len(pointTraces), dtype=np.result_type(baselineAmplitudes, backwardAmplitudes))
    polygonAmplitudes[forwardPositions] = baselineAmplitudes
    polygonAmplitudes[backwardPositions] = backwardAmplitudes
    polygonTimes = np.empty(2 * len(pointTraces), dtype=timeType)
    polygonTimes[forwardPositions] = pointTimes
    polygonTimes[backwardPositions] = pointTimes

    # Split into arrays per trace (returns a native Python list of 1D NumPy arrays)
    splitIndices = np.cumsum(2 * pointsPerTrace)[:-1]
    return {
        "amplitudeCoordinates": np.split(polygonAmplitudes, splitIndices),
        "timeCoordinates": np.split(polygonTimes, splitIndices)
    }


def __buildPatchesBySorting(workingData, offsetPosition, timeSampleInstants, fillMode, numTraces) -> WiggleCoordinatesType:
    # Prepare 2D time grid
    times2D = np.broadcast_to(timeSampleInstants[:, None], workingData.shape).astype(float)

    currentAmplitudes = workingData[:-1, :]
    nextAmplitudes = workingData[1:, :]
    currentTimes = times2D[:-1, :]
    nextTimes = times2D[1:, :]

    # Extract active points globally
    activeMask = workingData >= 0
    activeRowIndices, activeTraceIndices = np.where(activeMask)
    activeAmplitudesFlat = workingData[activeMask]
    activeTimesFlat = times2D[activeMask]
    activeSortKeys = activeRowIndices.astype(float)

    # Calculate exact zero-crossings globally
    crossingMask = ((currentAmplitudes < 0) & (nextAmplitudes > 0)) | ((currentAmplitudes > 0) & (nextAmplitudes < 0))
    crossingRowIndices, crossingTraceIndices = np.where(crossingMask)

    amplitudeDifferences = nextAmplitudes[crossingMask] - currentAmplitudes[crossingMask]
    safeAmplitudeDifferences = np.where(amplitudeDifferences == 0, 1e-10, amplitudeDifferences)

    crossingTimesFlat = currentTimes[crossingMask] + (nextTimes[crossingMask] - currentTimes[crossingMask]) * (0 - currentAmplitudes[crossingMask]) / safeAmplitudeDifferences
    crossingAmplitudesFlat = np.zeros_like(crossingTimesFlat)
    crossingSortKeys = crossingRowIndices.astype(float) + 0.5

    # Flatten all points
    allTraceIndices = np.concatenate([activeTraceIndices, crossingTraceIndices])
    allSortKeys = np.concatenate([activeSortKeys, crossingSortKeys])
    allAmplitudes = np.concatenate([activeAmplitudesFlat, crossingAmplitudesFlat])
    allTimes = np.concatenate([activeTimesFlat, crossingTimesFlat])

    # Build full closed polygons in a flat 1D space
    numberOfPoints = len(allAmplitudes)
    polygonTraceIndices = np.concatenate([allTraceIndices, allTraceIndices])
    polygonSortKeys = np.concatenate([allSortKeys, -allSortKeys])
    polygonPhase = np.concatenate([np.zeros(numberOfPoints), np.ones(numberOfPoints)])

    # Forward path (baseline) and backward path (wiggles)
    baselineAmplitudes = offsetPosition[allTraceIndices]
    
    if fillMode == "positive":
        backwardAmplitudes = offsetPosition[allTraceIndices] + allAmplitudes
    else:
        backwardAmplitudes = offsetPosition[allTraceIndices] - allAmplitudes

    polygonAmplitudesFlat = np.concatenate([baselineAmplitudes, backwardAmplitudes])
    polygonTimesFlat = np.concatenate([allTimes, allTimes])

    # Global sort to group by trace and properly order the polygon perimeter
    globalPolygonSortOrder = np.lexsort((polygonSortKeys, polygonPhase, polygonTraceIndices))

    sortedPolygonTraceIndices = polygonTraceIndices[globalPolygonSortOrder]
    sortedPolygonAmplitudes = polygonAmplitudesFlat[globalPolygonSortOrder]
    sortedPolygonTimes = polygonTimesFlat[globalPolygonSortOrder]

    # Split into arrays per trace (returns a native Python list of 1D NumPy arrays)
    traceLengths = np.bincount(sortedPolygonTraceIndices, minlength=numTraces)
    splitIndices = np.cumsum(traceLengths)[:-1]

    amplitudeCoordinates = np.split(sortedPolygonAmplitudes, splitIndices)
    timeCoordinates = np.split(sortedPolygonTimes, splitIndices)

    return {
        "amplitudeCoordinates": amplitudeCoordinates,
        "timeCoordinates": timeCoordinates
    }
