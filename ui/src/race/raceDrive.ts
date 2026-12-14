import { useEffect, useMemo, useRef, type RefObject } from 'react'
import { decideDrive, type DriveDecision, type ScreenRect } from '../maze/driveAssist'
import { isDwelling, trackFixation, type Fixation } from '../maze/dwell'
import type { Direction } from '../maze/gazeDirection'
import type { Maze, MazePosition } from '../maze/mazeGenerator'
import type { ScreenFraction } from '../vision/model'
import { currentViewport, type Viewport } from '../vision/viewport'
import {
  GAZE_DRIVE_RADIUS,
  GAZE_DWELL_MS,
  GAZE_DWELL_RADIUS,
  GAZE_MOVE_INTERVAL_MS,
  GAZE_PULL_SCALE,
  GAZE_TARGET_HOLD_CELLS,
} from '../config'
import type { Cell, RaceMazeData } from './raceClient'

/**
 * Wait this long for the server to confirm a gaze move before sending another
 * from the same cell. Without it, a move picked from a position the server
 * hasn't updated yet could be sent twice and overshoot.
 */
export const RACE_MOVE_CONFIRM_MS = 500

/** The server's maze in the solo maze's shape, so the solo steering can read it. */
export function raceGrid(data: RaceMazeData): Maze {
  return data.walls.map((row, r) =>
    row.map((walls, c) => ({ row: r, col: c, visited: true, walls: { ...walls } })),
  )
}

/**
 * The solo maze's steering applied to the race board: gaze is measured from
 * the player's own Pavlos, snaps to the nearest cell he can reach and returns
 * the first step there. The server still checks every move.
 */
export function decideRaceStep(
  gaze: ScreenFraction | null,
  me: MazePosition,
  grid: Maze,
  board: ScreenRect,
  viewport: Viewport,
  dwelling: boolean,
  heldTarget: MazePosition | null,
): DriveDecision {
  return decideDrive(gaze, me, grid, board, viewport, {
    radius: GAZE_DRIVE_RADIUS,
    pullScale: GAZE_PULL_SCALE,
    dwelling,
    heldTarget,
    holdCells: GAZE_TARGET_HOLD_CELLS,
  })
}

interface RaceDriveInput {
  /** Only steer while the race is on. */
  active: boolean
  gazePoint: ScreenFraction | null
  maze: RaceMazeData | null
  /** The player's position as the server last reported it. */
  me: Cell | null
  /** The race board element, to measure where the cells are on screen. */
  boardRef: RefObject<HTMLElement | null>
  onMove: (direction: Direction) => void
}

/** Steer the race by gaze the same way as the solo maze, sending each step to the server. */
export function useRaceDrive({ active, gazePoint, maze, me, boardRef, onMove }: RaceDriveInput): void {
  const grid = useMemo(() => (maze ? raceGrid(maze) : null), [maze])
  const gazeRef = useRef(gazePoint)
  const meRef = useRef(me)
  const fixationRef = useRef<Fixation | null>(null)
  meRef.current = me

  // A stare (gaze holding still) is what lets the pull ring move Pavlos.
  useEffect(() => {
    gazeRef.current = gazePoint
    fixationRef.current = trackFixation(
      fixationRef.current, gazePoint, Date.now(), currentViewport(), GAZE_DWELL_RADIUS,
    )
  }, [gazePoint])

  const hasGaze = gazePoint !== null
  useEffect(() => {
    if (!active || !hasGaze || !grid) return
    let heldTarget: MazePosition | null = null
    let sent: { from: Cell; at: number } | null = null

    function tick() {
      const position = meRef.current
      const rect = boardRef.current?.getBoundingClientRect()
      if (!position || !rect || !grid) return
      const now = Date.now()
      // The last move hasn't come back yet: don't pick a step from a stale position.
      if (sent && sent.from.row === position.row && sent.from.col === position.col &&
          now - sent.at < RACE_MOVE_CONFIRM_MS) {
        return
      }
      const decision = decideRaceStep(
        gazeRef.current, position, grid, rect, currentViewport(),
        isDwelling(fixationRef.current, now, GAZE_DWELL_MS), heldTarget,
      )
      heldTarget = decision.kind === 'drive' ? decision.target
        : decision.kind === 'stop' ? position : null
      if (decision.kind === 'drive') {
        onMove(decision.path[0])
        sent = { from: position, at: now }
      }
    }

    tick()
    const timer = setInterval(tick, GAZE_MOVE_INTERVAL_MS)
    return () => clearInterval(timer)
  }, [active, hasGaze, grid, boardRef, onMove])
}
