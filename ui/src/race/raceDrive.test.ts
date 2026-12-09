import { describe, expect, it } from 'vitest'
import { decideRaceStep, raceGrid } from './raceDrive'
import type { RaceMazeData } from './raceClient'

const open = { top: false, right: false, bottom: false, left: false }
const closed = { top: true, right: true, bottom: true, left: true }

// 2 x 3 board: the top row is open; the cell below the start is walled off from it.
const maze: RaceMazeData = {
  rows: 2,
  cols: 3,
  walls: [
    [{ ...open, top: true, left: true, bottom: true }, { ...open, top: true }, { ...open, top: true, right: true }],
    [closed, { ...open, bottom: true, left: true, right: true }, { ...open, bottom: true, right: true, left: true }],
  ],
  start: { row: 0, col: 0 },
  cheese: { row: 1, col: 2 },
}

// 300 x 200 px board in a 1000 x 800 viewport: 100 px cells.
const board = { left: 0, top: 0, width: 300, height: 200 }
const viewport = { width: 1000, height: 800 }
const at = (x: number, y: number) => ({ x: x / viewport.width, y: y / viewport.height })

describe('raceGrid', () => {
  it('turns the server maze into the solo maze shape, walls included', () => {
    const grid = raceGrid(maze)
    expect(grid).toHaveLength(2)
    expect(grid[0]).toHaveLength(3)
    expect(grid[1][0]).toMatchObject({ row: 1, col: 0, walls: closed })
    expect(grid[0][1].walls).toEqual({ ...open, top: true })
  })
})

describe('decideRaceStep', () => {
  const grid = raceGrid(maze)
  const me = { row: 0, col: 0 }

  it('drives toward the reachable cell the player looks at', () => {
    const decision = decideRaceStep(at(250, 50), me, grid, board, viewport, false, null)
    expect(decision).toMatchObject({ kind: 'drive', target: { row: 0, col: 2 }, path: ['right', 'right'] })
  })

  it('goes around a wall instead of through it', () => {
    // Looking below and right of Pavlos, where a wall blocks the way down: he
    // reaches the cell below-right by going right first, then down.
    const decision = decideRaceStep(at(100, 160), me, grid, board, viewport, false, null)
    expect(decision).toMatchObject({ kind: 'drive', target: { row: 1, col: 1 }, path: ['right', 'down'] })
  })

  it('holds still while the player looks at their own Pavlos', () => {
    expect(decideRaceStep(at(50, 50), me, grid, board, viewport, false, null).kind).toBe('stop')
  })

  it('moves nothing while the player looks far away', () => {
    expect(decideRaceStep(at(950, 750), me, grid, board, viewport, false, null).kind).toBe('explore')
  })
})
