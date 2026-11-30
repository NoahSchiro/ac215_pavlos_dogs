import { describe, expect, it, vi } from 'vitest'
import type { FaceLandmarker } from '@mediapipe/tasks-vision'
import { predictMazeFrame } from './predictFrame'
import { runGazeInference } from './gazeCapture'
import { GazeKalmanFilter } from '../gaze/kalman'
import type { GazeModel } from '../vision/model'

vi.mock('./gazeCapture', () => ({ runGazeInference: vi.fn() }))
vi.mock('../vision/camera', () => ({ captureCameraSettings: () => null }))

function predict(raw: { x: number; y: number }) {
  vi.mocked(runGazeInference).mockResolvedValueOnce(raw)
  return predictMazeFrame({
    video: { videoWidth: 640, videoHeight: 480 } as HTMLVideoElement,
    canvas: {} as HTMLCanvasElement,
    landmarker: {} as FaceLandmarker,
    model: {} as GazeModel,
    stream: {} as MediaStream,
    calibration: null,
    // The solo maze's margin: gaze may run past the screen edge.
    filter: new GazeKalmanFilter({ margin: 0.3 }),
    signal: new AbortController().signal,
  })
}

describe('predictMazeFrame', () => {
  it('keeps gaze past the screen edge, and still steers toward that edge', async () => {
    const result = await predict({ x: 1.1, y: 0.5 })
    expect(result?.point?.x).toBeCloseTo(1.1, 12)
    expect(result?.direction).toBe('right')
  })

  it('steers up for gaze above the screen', async () => {
    expect((await predict({ x: 0.5, y: -0.2 }))?.direction).toBe('up')
  })
})
