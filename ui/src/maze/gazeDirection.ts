import { calibrationMatchesFrame } from '../calibration/compatibility'
import type { CaptureCamera } from '../vision/camera'
import type { CalibrationSession } from '../calibration/record'
import { applyCalibration } from '../calibration/ridge'
import type { ScreenFraction } from '../vision/model'
import { GAZE_CENTER_MIN, GAZE_CENTER_MAX, GAZE_VERTICAL_OFFSET } from '../config'

export type Direction = 'up' | 'down' | 'left' | 'right'

// Use the dominant axis outside the center dead zone; ties use the vertical axis.
export function gazeToDirection(x: number, y: number): Direction | null {
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null
  if (x < 0 || x > 1 || y < 0 || y > 1) return null
  const dx = x < GAZE_CENTER_MIN ? x - GAZE_CENTER_MIN : x > GAZE_CENTER_MAX ? x - GAZE_CENTER_MAX : 0
  const dy = y < GAZE_CENTER_MIN ? y - GAZE_CENTER_MIN : y > GAZE_CENTER_MAX ? y - GAZE_CENTER_MAX : 0
  if (dx === 0 && dy === 0) return null
  if (Math.abs(dx) > Math.abs(dy)) return dx < 0 ? 'left' : 'right'
  return dy < 0 ? 'up' : 'down'
}

export function prepareGameplayGaze(
  raw: ScreenFraction,
  session: CalibrationSession | null | undefined,
  camera: CaptureCamera | null,
  image: { cols: number; rows: number },
  /** Corrected points are clamped to [-margin, 1 + margin]. */
  margin = 0,
  /** Added to the corrected y before the clamp; ignored without calibration. */
  verticalOffset = GAZE_VERTICAL_OFFSET,
): { point: ScreenFraction; calibrated: boolean } | null {
  if (!Number.isFinite(raw.x) || !Number.isFinite(raw.y)) return null
  if (!calibrationMatchesFrame(session, camera, image)) return { point: raw, calibrated: false }
  try {
    const point = applyCalibration(raw, session!.record.calibration.fit)
    if (!Number.isFinite(point.x) || !Number.isFinite(point.y)) return null
    const clamp = (v: number) => Math.max(0 - margin, Math.min(1 + margin, v))
    return { calibrated: true, point: { x: clamp(point.x), y: clamp(point.y + verticalOffset) } }
  } catch { return null }
}
