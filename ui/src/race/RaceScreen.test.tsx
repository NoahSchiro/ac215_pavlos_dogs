import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { RaceScreen } from './RaceScreen'
import type { RaceMazeData } from './raceClient'

// The camera/model loop is tested elsewhere; by default gaze is "not looking anywhere".
let mockLayoutMatches = true
let mockGazePoint: { x: number; y: number } | null = null
vi.mock('../gaze/useGazeTracking', () => ({
  useGazeTracking: () => ({
    videoRef: { current: null },
    canvasRef: { current: null },
    gazeDirection: null,
    gazePoint: mockGazePoint,
    statusText: 'Tracking gaze',
    layoutMatches: mockLayoutMatches,
  }),
}))

/** A stand-in for the browser WebSocket that lets the test play the server. */
class FakeSocket {
  static OPEN = 1
  static instances: FakeSocket[] = []
  readyState = FakeSocket.OPEN
  sent: string[] = []
  closed = false
  onmessage: ((event: { data: string }) => void) | null = null
  onerror: (() => void) | null = null
  onclose: (() => void) | null = null
  url: string
  constructor(url: string) {
    this.url = url
    FakeSocket.instances.push(this)
  }
  send(data: string) {
    this.sent.push(data)
  }
  close() {
    this.closed = true
  }
  receive(message: unknown) {
    act(() => this.onmessage?.({ data: JSON.stringify(message) }))
  }
  /** The server drops the connection (restart, network loss). */
  serverClose() {
    act(() => this.onclose?.())
  }
}

const open = { top: false, right: false, bottom: false, left: false }
const maze: RaceMazeData = {
  rows: 2,
  cols: 2,
  walls: [
    [open, open],
    [open, open],
  ],
  start: { row: 0, col: 0 },
  cheese: { row: 1, col: 1 },
}

function state(players: Record<string, { row: number; col: number }>, winner: number | null = null) {
  return { type: 'state', started: Object.keys(players).length === 2, players, winner }
}

describe('RaceScreen', () => {
  beforeEach(() => {
    FakeSocket.instances = []
    vi.stubGlobal('WebSocket', FakeSocket)
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({ ok: true, json: async () => ({ code: 'ABCD' }) }),
    )
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    mockLayoutMatches = true
    mockGazePoint = null
    vi.restoreAllMocks()
  })

  async function createAndJoin() {
    render(<RaceScreen onBack={() => {}} serverUrl="http://server.test" />)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Create race' }))
    })
    const socket = FakeSocket.instances[0]
    expect(socket.url).toBe('ws://server.test/rooms/ABCD/ws')
    socket.receive({ type: 'welcome', player: 1, maze })
    return socket
  }

  it('creates a race and shows the code to share', async () => {
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 0, col: 0 } }))
    expect(screen.getByLabelText('Your race code')).toHaveTextContent('ABCD')

    // Waiting for the opponent: arrow keys don't send moves yet.
    fireEvent.keyDown(window, { key: 'ArrowDown' })
    fireEvent.keyUp(window, { key: 'ArrowDown' })
    expect(socket.sent).toEqual([])
  })

  it('says so when the server drops the connection mid-race', async () => {
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 0, col: 0 }, '2': { row: 0, col: 1 } }))
    socket.serverClose()
    expect(screen.getByRole('alert')).toHaveTextContent('Lost connection to the race server.')
    expect(screen.getByRole('button', { name: 'Create race' })).toBeInTheDocument()
  })

  it('keeps the result on screen if the connection closes after the race', async () => {
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 1, col: 1 }, '2': { row: 0, col: 1 } }, 1))
    socket.serverClose()
    expect(screen.getByRole('status')).toHaveTextContent('You found the cheese first!')
  })

  it('explains a race that already started', () => {
    render(<RaceScreen onBack={() => {}} serverUrl="http://server.test" />)
    fireEvent.change(screen.getByLabelText('Race code'), { target: { value: 'abcd' } })
    fireEvent.click(screen.getByRole('button', { name: 'Join' }))
    FakeSocket.instances[0].receive({ type: 'error', reason: 'race_started' })
    expect(screen.getByRole('alert')).toHaveTextContent('That race has already started.')
  })

  it('steers by gaze like the solo maze: looking at a reachable cell sends the step', async () => {
    // A 200 x 200 px board (100 px cells) at the top left of jsdom's window.
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(
      { left: 0, top: 0, width: 200, height: 200, right: 200, bottom: 200, x: 0, y: 0, toJSON: () => ({}) } as DOMRect,
    )
    // Looking at the cell to the right of Pavlos (centre 150, 50).
    mockGazePoint = { x: 150 / window.innerWidth, y: 50 / window.innerHeight }
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 0, col: 0 }, '2': { row: 1, col: 0 } }))
    expect(socket.sent.map((m) => JSON.parse(m))).toContainEqual({ type: 'move', direction: 'right' })
    expect(screen.getByTestId('race-drive-area')).toBeInTheDocument()
  })

  it('offers to restore full screen when the window no longer matches the calibration', async () => {
    mockLayoutMatches = false
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 0, col: 0 }, '2': { row: 0, col: 1 } }))
    expect(screen.getByRole('button', { name: 'Restore full screen' })).toBeInTheDocument()
  })

  it('shows the opponent as a ghost and sends arrow-key moves', async () => {
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 0, col: 0 }, '2': { row: 0, col: 1 } }))
    expect(screen.getByTestId('race-me')).toBeInTheDocument()
    expect(screen.getByTestId('race-ghost')).toBeInTheDocument()

    fireEvent.keyDown(window, { key: 'ArrowDown' })
    fireEvent.keyUp(window, { key: 'ArrowDown' })
    expect(socket.sent.map((m) => JSON.parse(m))).toEqual([{ type: 'move', direction: 'down' }])
  })

  it('announces the winner', async () => {
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 1, col: 1 }, '2': { row: 0, col: 1 } }, 1))
    expect(screen.getByRole('status')).toHaveTextContent('You found the cheese first!')
  })

  it('tells you when the opponent leaves', async () => {
    const socket = await createAndJoin()
    socket.receive(state({ '1': { row: 0, col: 0 }, '2': { row: 0, col: 1 } }))
    socket.receive({ type: 'opponent_left' })
    expect(screen.getByText('Your opponent left the race.')).toBeInTheDocument()
  })

  it('shows an error for a bad join code', () => {
    render(<RaceScreen onBack={() => {}} serverUrl="http://server.test" />)
    fireEvent.change(screen.getByLabelText('Race code'), { target: { value: 'zzzz' } })
    fireEvent.click(screen.getByRole('button', { name: 'Join' }))
    const socket = FakeSocket.instances[0]
    expect(socket.url).toBe('ws://server.test/rooms/ZZZZ/ws')
    socket.receive({ type: 'error', reason: 'room_not_found' })
    expect(screen.getByRole('alert')).toHaveTextContent('No race with that code')
  })

  it('closes the connection when leaving the screen', async () => {
    const { unmount } = render(<RaceScreen onBack={() => {}} serverUrl="http://server.test" />)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Create race' }))
    })
    unmount()
    expect(FakeSocket.instances[0].closed).toBe(true)
  })
})

describe('RaceMaze rolling', () => {
  it('rolls Pavlos a quarter turn per move, like the solo maze', async () => {
    const { RaceMaze } = await import('./RaceMaze')
    const { rerender } = render(
      <RaceMaze maze={maze} me={{ row: 0, col: 0 }} ghost={null} showCheese />,
    )
    const img = () => screen.getByAltText('You')
    expect(img()).toHaveAttribute('src', '/pavlos_smile.png')

    rerender(<RaceMaze maze={maze} me={{ row: 0, col: 1 }} ghost={null} showCheese />)
    expect(img().style.transform).toBe('rotate(90deg)')
    expect(img()).toHaveAttribute('src', '/pavlos_frown.png')

    rerender(<RaceMaze maze={maze} me={{ row: 0, col: 0 }} ghost={null} showCheese />)
    expect(img().style.transform).toBe('rotate(0deg)')
  })
})
