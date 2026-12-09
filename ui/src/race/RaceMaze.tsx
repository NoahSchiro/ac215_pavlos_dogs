import { useState, type CSSProperties, type RefObject } from 'react'
import { GAZE_DRIVE_RADIUS, GAZE_PULL_SCALE, PLAYER_SIZE_PERCENT, raceMazeDisplaySize } from '../config'
import type { Cell, RaceMazeData } from './raceClient'
import '../maze/Maze.css'
import './race.css'

interface Props {
  maze: RaceMazeData
  me: Cell
  /** The opponent, drawn as a faded ghost in the same maze. Null hides it. */
  ghost: Cell | null
  showCheese: boolean
  /** Which players have won, so they stop rolling and smile. */
  meWon?: boolean
  ghostWon?: boolean
  /** Set to the board element, so gaze steering can measure where the cells are. */
  boardRef?: RefObject<HTMLDivElement | null>
  /** Outline the drive area and pull ring around the player, as in the solo maze. */
  showDriveArea?: boolean
}

const wall = (closed: boolean) => (closed ? '2px solid var(--maze-wall)' : 'none')

function placement(cell: Cell, maze: RaceMazeData) {
  return {
    left: `${((cell.col + 0.5) / maze.cols) * 100}%`,
    top: `${((cell.row + 0.5) / maze.rows) * 100}%`,
    width: `${PLAYER_SIZE_PERCENT / maze.cols}%`,
    height: `${PLAYER_SIZE_PERCENT / maze.rows}%`,
  }
}

/**
 * Pavlos rolls like in the solo maze: a quarter turn per step, clockwise for
 * right/down and counter-clockwise for left/up. He smiles until he first moves
 * and again once he wins.
 */
function RollingPavlos({
  cell,
  maze,
  won,
  ghost,
}: {
  cell: Cell
  maze: RaceMazeData
  won: boolean
  ghost: boolean
}) {
  const [previous, setPrevious] = useState(cell)
  const [rotation, setRotation] = useState(0)
  const [hasMoved, setHasMoved] = useState(false)

  // The server sent a new position: roll one quarter turn in that direction.
  if (previous.row !== cell.row || previous.col !== cell.col) {
    const forward = cell.row > previous.row || cell.col > previous.col
    setPrevious(cell)
    setRotation(rotation + (forward ? 90 : -90))
    setHasMoved(true)
  }

  return (
    <div
      className={ghost ? 'maze-player race-ghost' : 'maze-player'}
      data-testid={ghost ? 'race-ghost' : 'race-me'}
      style={placement(cell, maze)}
    >
      <img
        src={!hasMoved || won ? '/pavlos_smile.png' : '/pavlos_frown.png'}
        alt={ghost ? 'Opponent' : 'You'}
        draggable={false}
        style={{ transform: `rotate(${won ? 0 : rotation}deg)` }}
      />
    </div>
  )
}

/** Draws the server's maze, the player, and the opponent's ghost. */
export function RaceMaze({
  maze, me, ghost, showCheese, meWon = false, ghostWon = false, boardRef, showDriveArea = false,
}: Props) {
  const centre = {
    left: `${((me.col + 0.5) / maze.cols) * 100}%`,
    top: `${((me.row + 0.5) / maze.rows) * 100}%`,
  }
  return (
    <div
      ref={boardRef}
      className="maze"
      role="group"
      aria-label="Race maze"
      style={{
        // Fit the screen like the solo maze (Maze.css sizes .maze by --maze-size),
        // with square cells whatever the board's shape.
        '--maze-size': raceMazeDisplaySize(maze.rows, maze.cols),
        aspectRatio: `${maze.cols} / ${maze.rows}`,
        gridTemplateColumns: `repeat(${maze.cols}, minmax(0, 1fr))`,
        gridTemplateRows: `repeat(${maze.rows}, minmax(0, 1fr))`,
      } as CSSProperties}
    >
      {maze.walls.map((row, r) =>
        row.map((walls, c) => (
          <div
            key={`${r}-${c}`}
            className="maze-cell"
            style={{
              gridRow: r + 1,
              gridColumn: c + 1,
              borderTop: wall(walls.top),
              borderRight: wall(walls.right),
              borderBottom: wall(walls.bottom),
              borderLeft: wall(walls.left),
            }}
          />
        )),
      )}

      {showCheese && (
        <div
          className="maze-cheese"
          role="img"
          aria-label="Cheese goal"
          style={{ gridRow: maze.cheese.row + 1, gridColumn: maze.cheese.col + 1 }}
        >
          <img src="/cheese.svg" alt="" draggable={false} />
        </div>
      )}

      {/* Where gaze steers this player's Pavlos, and the ring where a stare pulls him */}
      {showDriveArea && !meWon && (
        <>
          <div
            className="maze-drive-area maze-pull-area"
            data-testid="race-pull-area"
            aria-hidden="true"
            style={{
              ...centre,
              '--drive-rx': GAZE_DRIVE_RADIUS.x * GAZE_PULL_SCALE,
              '--drive-ry': GAZE_DRIVE_RADIUS.y * GAZE_PULL_SCALE,
            } as CSSProperties}
          />
          <div
            className="maze-drive-area"
            data-testid="race-drive-area"
            aria-hidden="true"
            style={{ ...centre, '--drive-rx': GAZE_DRIVE_RADIUS.x, '--drive-ry': GAZE_DRIVE_RADIUS.y } as CSSProperties}
          />
        </>
      )}

      {ghost && <RollingPavlos cell={ghost} maze={maze} won={ghostWon} ghost />}
      <RollingPavlos cell={me} maze={maze} won={meWon} ghost={false} />
    </div>
  )
}
