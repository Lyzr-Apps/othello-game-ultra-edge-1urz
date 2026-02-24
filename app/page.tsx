"use client";

import React, { useState, useCallback, useEffect, useRef } from "react";
import { IoRefreshSharp } from "react-icons/io5";
import { FaCrown, FaCircle } from "react-icons/fa";
import { BsArrowRepeat } from "react-icons/bs";
import { RiRobot2Fill } from "react-icons/ri";
import { HiUser } from "react-icons/hi2";
import { TbEqual } from "react-icons/tb";

// ─── TYPES ─────────────────────────────────────────────────────────────────────

type CellState = "black" | "white" | null;
type Player = "black" | "white";

interface Position {
  row: number;
  col: number;
}

// ─── CONSTANTS ─────────────────────────────────────────────────────────────────

const BOARD_SIZE = 8;
const DIRECTIONS: [number, number][] = [
  [-1, -1], [-1, 0], [-1, 1],
  [0, -1],           [0, 1],
  [1, -1],  [1, 0],  [1, 1],
];

// AI weights for positional evaluation (classic Othello heuristic)
const POSITION_WEIGHTS: number[][] = [
  [100, -20, 10,  5,  5, 10, -20, 100],
  [-20, -50, -2, -2, -2, -2, -50, -20],
  [ 10,  -2,  1,  1,  1,  1,  -2,  10],
  [  5,  -2,  1,  0,  0,  1,  -2,   5],
  [  5,  -2,  1,  0,  0,  1,  -2,   5],
  [ 10,  -2,  1,  1,  1,  1,  -2,  10],
  [-20, -50, -2, -2, -2, -2, -50, -20],
  [100, -20, 10,  5,  5, 10, -20, 100],
];

// ─── GAME LOGIC HELPERS ────────────────────────────────────────────────────────

function createInitialBoard(): CellState[][] {
  const board: CellState[][] = Array.from({ length: BOARD_SIZE }, () =>
    Array(BOARD_SIZE).fill(null)
  );
  board[3][3] = "white";
  board[3][4] = "black";
  board[4][3] = "black";
  board[4][4] = "white";
  return board;
}

function isInBounds(row: number, col: number): boolean {
  return row >= 0 && row < BOARD_SIZE && col >= 0 && col < BOARD_SIZE;
}

function getFlippableInDirection(
  board: CellState[][],
  row: number,
  col: number,
  dr: number,
  dc: number,
  player: Player
): Position[] {
  const opponent: Player = player === "black" ? "white" : "black";
  const flippable: Position[] = [];
  let r = row + dr;
  let c = col + dc;

  while (isInBounds(r, c) && board[r][c] === opponent) {
    flippable.push({ row: r, col: c });
    r += dr;
    c += dc;
  }

  if (flippable.length > 0 && isInBounds(r, c) && board[r][c] === player) {
    return flippable;
  }
  return [];
}

function getFlippablePieces(
  board: CellState[][],
  row: number,
  col: number,
  player: Player
): Position[] {
  if (board[row][col] !== null) return [];

  const allFlippable: Position[] = [];
  for (const [dr, dc] of DIRECTIONS) {
    allFlippable.push(...getFlippableInDirection(board, row, col, dr, dc, player));
  }
  return allFlippable;
}

function isValidMove(
  board: CellState[][],
  row: number,
  col: number,
  player: Player
): boolean {
  return getFlippablePieces(board, row, col, player).length > 0;
}

function getValidMoves(board: CellState[][], player: Player): Position[] {
  const moves: Position[] = [];
  for (let r = 0; r < BOARD_SIZE; r++) {
    for (let c = 0; c < BOARD_SIZE; c++) {
      if (isValidMove(board, r, c, player)) {
        moves.push({ row: r, col: c });
      }
    }
  }
  return moves;
}

function applyMove(
  board: CellState[][],
  row: number,
  col: number,
  player: Player
): { newBoard: CellState[][]; flipped: Position[] } {
  const flipped = getFlippablePieces(board, row, col, player);
  const newBoard = board.map((r) => [...r]);
  newBoard[row][col] = player;
  for (const pos of flipped) {
    newBoard[pos.row][pos.col] = player;
  }
  return { newBoard, flipped };
}

function countPieces(board: CellState[][]): { black: number; white: number } {
  let black = 0;
  let white = 0;
  for (let r = 0; r < BOARD_SIZE; r++) {
    for (let c = 0; c < BOARD_SIZE; c++) {
      if (board[r][c] === "black") black++;
      else if (board[r][c] === "white") white++;
    }
  }
  return { black, white };
}

// ─── AI LOGIC (Minimax with Alpha-Beta Pruning) ────────────────────────────────

function evaluateBoard(board: CellState[][], aiPlayer: Player): number {
  const opponent = aiPlayer === "white" ? "black" : "white";
  let score = 0;

  // Positional weights
  for (let r = 0; r < BOARD_SIZE; r++) {
    for (let c = 0; c < BOARD_SIZE; c++) {
      if (board[r][c] === aiPlayer) {
        score += POSITION_WEIGHTS[r][c];
      } else if (board[r][c] === opponent) {
        score -= POSITION_WEIGHTS[r][c];
      }
    }
  }

  // Mobility (number of valid moves)
  const aiMoves = getValidMoves(board, aiPlayer).length;
  const oppMoves = getValidMoves(board, opponent).length;
  score += (aiMoves - oppMoves) * 5;

  return score;
}

function minimax(
  board: CellState[][],
  depth: number,
  alpha: number,
  beta: number,
  isMaximizing: boolean,
  aiPlayer: Player
): number {
  const opponent: Player = aiPlayer === "white" ? "black" : "white";
  const currentPlayer = isMaximizing ? aiPlayer : opponent;

  if (depth === 0) {
    return evaluateBoard(board, aiPlayer);
  }

  const moves = getValidMoves(board, currentPlayer);
  if (moves.length === 0) {
    const otherMoves = getValidMoves(
      board,
      currentPlayer === "black" ? "white" : "black"
    );
    if (otherMoves.length === 0) {
      // Game over
      const pieces = countPieces(board);
      const aiCount = aiPlayer === "white" ? pieces.white : pieces.black;
      const oppCount = aiPlayer === "white" ? pieces.black : pieces.white;
      if (aiCount > oppCount) return 10000;
      if (aiCount < oppCount) return -10000;
      return 0;
    }
    return minimax(board, depth - 1, alpha, beta, !isMaximizing, aiPlayer);
  }

  if (isMaximizing) {
    let maxEval = -Infinity;
    for (const move of moves) {
      const { newBoard } = applyMove(board, move.row, move.col, currentPlayer);
      const evalScore = minimax(newBoard, depth - 1, alpha, beta, false, aiPlayer);
      maxEval = Math.max(maxEval, evalScore);
      alpha = Math.max(alpha, evalScore);
      if (beta <= alpha) break;
    }
    return maxEval;
  } else {
    let minEval = Infinity;
    for (const move of moves) {
      const { newBoard } = applyMove(board, move.row, move.col, currentPlayer);
      const evalScore = minimax(newBoard, depth - 1, alpha, beta, true, aiPlayer);
      minEval = Math.min(minEval, evalScore);
      beta = Math.min(beta, evalScore);
      if (beta <= alpha) break;
    }
    return minEval;
  }
}

function getAIMove(board: CellState[][], aiPlayer: Player): Position | null {
  const moves = getValidMoves(board, aiPlayer);
  if (moves.length === 0) return null;

  // Adaptive depth based on game progress
  const pieces = countPieces(board);
  const totalPieces = pieces.black + pieces.white;
  const depth = totalPieces > 50 ? 6 : totalPieces > 40 ? 5 : 4;

  let bestMove = moves[0];
  let bestScore = -Infinity;

  for (const move of moves) {
    const { newBoard } = applyMove(board, move.row, move.col, aiPlayer);
    const score = minimax(newBoard, depth, -Infinity, Infinity, false, aiPlayer);
    if (score > bestScore) {
      bestScore = score;
      bestMove = move;
    }
  }

  return bestMove;
}

// ─── MAIN COMPONENT ────────────────────────────────────────────────────────────

export default function OthelloGame() {
  const [board, setBoard] = useState<CellState[][]>(createInitialBoard);
  const [currentPlayer, setCurrentPlayer] = useState<Player>("black");
  const [validMoves, setValidMoves] = useState<Position[]>([]);
  const [isAIThinking, setIsAIThinking] = useState(false);
  const [gameOver, setGameOver] = useState(false);
  const [showModal, setShowModal] = useState(false);
  const [flippingCells, setFlippingCells] = useState<Set<string>>(new Set());
  const [placedCell, setPlacedCell] = useState<string | null>(null);
  const [prevScores, setPrevScores] = useState<{ black: number; white: number }>({
    black: 2,
    white: 2,
  });
  const [scoreAnimating, setScoreAnimating] = useState<{
    black: boolean;
    white: boolean;
  }>({ black: false, white: false });
  const [passMessage, setPassMessage] = useState<string | null>(null);

  const aiThinkingRef = useRef(false);

  const scores = countPieces(board);

  // Update valid moves whenever board or player changes
  useEffect(() => {
    if (!gameOver && currentPlayer === "black" && !isAIThinking) {
      setValidMoves(getValidMoves(board, "black"));
    } else {
      setValidMoves([]);
    }
  }, [board, currentPlayer, gameOver, isAIThinking]);

  // Score animation trigger
  useEffect(() => {
    const blackChanged = scores.black !== prevScores.black;
    const whiteChanged = scores.white !== prevScores.white;
    if (blackChanged || whiteChanged) {
      setScoreAnimating({ black: blackChanged, white: whiteChanged });
      setPrevScores(scores);
      const timer = setTimeout(() => {
        setScoreAnimating({ black: false, white: false });
      }, 300);
      return () => clearTimeout(timer);
    }
  }, [scores, prevScores]);

  // Check for game flow after board changes
  const checkGameFlow = useCallback(
    (newBoard: CellState[][], nextPlayer: Player) => {
      const nextMoves = getValidMoves(newBoard, nextPlayer);
      const otherPlayer: Player = nextPlayer === "black" ? "white" : "black";
      const otherMoves = getValidMoves(newBoard, otherPlayer);

      if (nextMoves.length === 0 && otherMoves.length === 0) {
        // Game over
        setGameOver(true);
        setTimeout(() => setShowModal(true), 500);
        return;
      }

      if (nextMoves.length === 0) {
        // Current player must pass
        const passMsg =
          nextPlayer === "black"
            ? "You have no valid moves. Pass!"
            : "AI has no valid moves. Pass!";
        setPassMessage(passMsg);
        setTimeout(() => {
          setPassMessage(null);
          setCurrentPlayer(otherPlayer);
        }, 1200);
        return;
      }

      setCurrentPlayer(nextPlayer);
    },
    []
  );

  // AI Move execution
  useEffect(() => {
    if (currentPlayer === "white" && !gameOver && !aiThinkingRef.current) {
      aiThinkingRef.current = true;
      setIsAIThinking(true);

      const timer = setTimeout(() => {
        const aiMove = getAIMove(board, "white");
        if (aiMove) {
          const { newBoard, flipped } = applyMove(
            board,
            aiMove.row,
            aiMove.col,
            "white"
          );

          // Animate placement
          setPlacedCell(`${aiMove.row}-${aiMove.col}`);

          // Animate flips with staggered delays
          const flipSet = new Set<string>();
          flipped.forEach((pos) => flipSet.add(`${pos.row}-${pos.col}`));
          setTimeout(() => {
            setFlippingCells(flipSet);
          }, 200);

          setTimeout(() => {
            setBoard(newBoard);
            setFlippingCells(new Set());
            setPlacedCell(null);
            setIsAIThinking(false);
            aiThinkingRef.current = false;
            checkGameFlow(newBoard, "black");
          }, 650);
        } else {
          setIsAIThinking(false);
          aiThinkingRef.current = false;
          checkGameFlow(board, "black");
        }
      }, 600);

      return () => clearTimeout(timer);
    }
  }, [currentPlayer, gameOver, board, checkGameFlow]);

  // Player move handler
  const handleCellClick = useCallback(
    (row: number, col: number) => {
      if (
        gameOver ||
        isAIThinking ||
        currentPlayer !== "black" ||
        !isValidMove(board, row, col, "black")
      ) {
        return;
      }

      const { newBoard, flipped } = applyMove(board, row, col, "black");

      // Animate placement
      setPlacedCell(`${row}-${col}`);

      // Animate flips
      const flipSet = new Set<string>();
      flipped.forEach((pos) => flipSet.add(`${pos.row}-${pos.col}`));
      setTimeout(() => {
        setFlippingCells(flipSet);
      }, 150);

      setTimeout(() => {
        setBoard(newBoard);
        setFlippingCells(new Set());
        setPlacedCell(null);
        checkGameFlow(newBoard, "white");
      }, 550);
    },
    [board, currentPlayer, gameOver, isAIThinking, checkGameFlow]
  );

  // Reset game
  const resetGame = useCallback(() => {
    setBoard(createInitialBoard());
    setCurrentPlayer("black");
    setGameOver(false);
    setShowModal(false);
    setIsAIThinking(false);
    aiThinkingRef.current = false;
    setFlippingCells(new Set());
    setPlacedCell(null);
    setPrevScores({ black: 2, white: 2 });
    setPassMessage(null);
  }, []);

  // Determine winner
  const getWinner = (): "black" | "white" | "draw" => {
    if (scores.black > scores.white) return "black";
    if (scores.white > scores.black) return "white";
    return "draw";
  };

  const isHighlighted = (row: number, col: number): boolean => {
    return validMoves.some((m) => m.row === row && m.col === col);
  };

  return (
    <div className="min-h-screen bg-[hsl(150,30%,4%)] flex flex-col items-center justify-center p-4 relative overflow-hidden select-none">
      {/* Background Decoration */}
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute top-0 left-1/4 w-96 h-96 bg-[hsl(142,60%,35%)] opacity-[0.03] rounded-full blur-3xl" />
        <div className="absolute bottom-0 right-1/4 w-80 h-80 bg-[hsl(142,60%,35%)] opacity-[0.02] rounded-full blur-3xl" />
      </div>

      {/* Header */}
      <header className="mb-6 text-center z-10 w-full max-w-xl">
        <h1 className="text-3xl md:text-4xl font-bold text-[hsl(120,15%,95%)] tracking-tight font-sans mb-3">
          Othello
        </h1>

        {/* Turn Indicator */}
        <div className="inline-flex items-center gap-2.5 px-5 py-2 rounded-full border border-[hsl(150,22%,15%)] bg-[hsl(150,30%,6%)]/85 backdrop-blur-sm">
          {isAIThinking ? (
            <>
              <RiRobot2Fill className="text-[hsl(142,60%,35%)] text-lg" />
              <span className="text-[hsl(120,12%,60%)] text-sm font-medium">
                AI is thinking
              </span>
              <span className="flex gap-0.5 ml-1">
                <span className="thinking-dot w-1.5 h-1.5 rounded-full bg-[hsl(142,60%,35%)]" />
                <span className="thinking-dot w-1.5 h-1.5 rounded-full bg-[hsl(142,60%,35%)]" />
                <span className="thinking-dot w-1.5 h-1.5 rounded-full bg-[hsl(142,60%,35%)]" />
              </span>
            </>
          ) : gameOver ? (
            <>
              <FaCrown className="text-yellow-500 text-lg" />
              <span className="text-[hsl(120,15%,95%)] text-sm font-medium">
                Game Over
              </span>
            </>
          ) : (
            <>
              <HiUser className="text-[hsl(142,60%,35%)] text-lg" />
              <span className="text-[hsl(120,15%,95%)] text-sm font-medium">
                Your Turn
              </span>
            </>
          )}
        </div>
      </header>

      {/* Main Game Area */}
      <div className="flex items-center gap-4 md:gap-8 z-10 w-full max-w-2xl justify-center">
        {/* Player Score */}
        <ScoreCard
          label="You"
          color="black"
          count={scores.black}
          icon={<HiUser className="text-xl" />}
          isActive={currentPlayer === "black" && !gameOver}
          animating={scoreAnimating.black}
        />

        {/* Game Board */}
        <div className="relative">
          {/* Pass Message Overlay */}
          {passMessage && (
            <div className="absolute inset-0 z-20 flex items-center justify-center">
              <div className="bg-[hsl(150,30%,9%)]/95 backdrop-blur-sm border border-[hsl(142,60%,35%)]/30 rounded-xl px-6 py-3 shadow-lg">
                <p className="text-[hsl(120,15%,95%)] text-sm font-medium text-center">
                  {passMessage}
                </p>
              </div>
            </div>
          )}

          <div
            className="grid grid-cols-8 gap-0 rounded-xl overflow-hidden shadow-2xl border-2 border-[hsl(150,22%,15%)]"
            style={{
              boxShadow:
                "0 0 40px rgba(34,197,94,0.06), 0 25px 50px rgba(0,0,0,0.4)",
            }}
          >
            {board.map((row, rowIdx) =>
              row.map((cell, colIdx) => {
                const highlighted = isHighlighted(rowIdx, colIdx);
                const cellKey = `${rowIdx}-${colIdx}`;
                const isFlipping = flippingCells.has(cellKey);
                const isPlaced = placedCell === cellKey;

                return (
                  <button
                    key={cellKey}
                    onClick={() => handleCellClick(rowIdx, colIdx)}
                    disabled={!highlighted || isAIThinking || gameOver}
                    className={`
                      relative w-[clamp(36px,9vw,56px)] h-[clamp(36px,9vw,56px)]
                      bg-[hsl(142,45%,28%)] border border-[hsl(142,35%,22%)]/40
                      flex items-center justify-center
                      transition-all duration-150
                      ${
                        highlighted && !isAIThinking
                          ? "cursor-pointer hover:bg-[hsl(142,45%,32%)]"
                          : "cursor-default"
                      }
                    `}
                    aria-label={`Row ${rowIdx + 1}, Column ${colIdx + 1}${
                      cell ? ` - ${cell}` : highlighted ? " - valid move" : ""
                    }`}
                  >
                    {/* Cell piece */}
                    {cell && (
                      <div
                        className={`
                          w-[72%] h-[72%] rounded-full
                          ${isFlipping ? "flip-animation" : ""}
                          ${isPlaced ? "place-animation" : ""}
                          transition-colors duration-200
                        `}
                        style={{
                          background:
                            cell === "black"
                              ? "radial-gradient(circle at 35% 35%, #4a4a4a, #1a1a1a, #000)"
                              : "radial-gradient(circle at 35% 35%, #fff, #e8e8e8, #c0c0c0)",
                          boxShadow:
                            cell === "black"
                              ? "inset 0 2px 4px rgba(255,255,255,0.1), 0 3px 6px rgba(0,0,0,0.5)"
                              : "inset 0 2px 4px rgba(255,255,255,0.8), 0 3px 6px rgba(0,0,0,0.3)",
                        }}
                      />
                    )}

                    {/* Valid move indicator */}
                    {highlighted && !cell && (
                      <div className="highlight-pulse w-[30%] h-[30%] rounded-full bg-[hsl(120,15%,95%)]/50" />
                    )}
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* AI Score */}
        <ScoreCard
          label="AI"
          color="white"
          count={scores.white}
          icon={<RiRobot2Fill className="text-xl" />}
          isActive={currentPlayer === "white" && !gameOver}
          animating={scoreAnimating.white}
        />
      </div>

      {/* Action Bar */}
      <div className="mt-6 z-10">
        <button
          onClick={resetGame}
          className="flex items-center gap-2 px-6 py-2.5 rounded-lg
            bg-[hsl(150,25%,12%)] border border-[hsl(150,22%,15%)]
            text-[hsl(120,15%,95%)] text-sm font-medium
            hover:bg-[hsl(150,25%,16%)] hover:border-[hsl(142,60%,35%)]/30
            active:scale-[0.97]
            transition-all duration-200"
        >
          <IoRefreshSharp className="text-lg" />
          Reset
        </button>
      </div>

      {/* Game Over Modal */}
      {showModal && (
        <GameOverModal
          winner={getWinner()}
          scores={scores}
          onPlayAgain={resetGame}
        />
      )}
    </div>
  );
}

// ─── SCORE CARD COMPONENT ──────────────────────────────────────────────────────

interface ScoreCardProps {
  label: string;
  color: "black" | "white";
  count: number;
  icon: React.ReactNode;
  isActive: boolean;
  animating: boolean;
}

function ScoreCard({
  label,
  color,
  count,
  icon,
  isActive,
  animating,
}: ScoreCardProps) {
  return (
    <div
      className={`
        flex flex-col items-center gap-2 px-4 py-4 rounded-xl
        border transition-all duration-300
        bg-[hsl(150,30%,6%)]/85 backdrop-blur-sm
        min-w-[80px]
        ${
          isActive
            ? "border-[hsl(142,60%,35%)]/50 shadow-[0_0_20px_rgba(34,197,94,0.1)]"
            : "border-[hsl(150,22%,15%)]"
        }
      `}
    >
      <div
        className={`
        flex items-center justify-center w-9 h-9 rounded-full
        ${
          isActive
            ? "text-[hsl(142,60%,35%)]"
            : "text-[hsl(120,12%,60%)]"
        }
      `}
      >
        {icon}
      </div>
      <span className="text-[hsl(120,12%,60%)] text-xs font-medium uppercase tracking-wider">
        {label}
      </span>
      <div className="flex items-center gap-2">
        <FaCircle
          className={`text-xs ${
            color === "black" ? "text-gray-800" : "text-gray-100"
          }`}
          style={{
            filter:
              color === "black"
                ? "drop-shadow(0 0 2px rgba(0,0,0,0.5))"
                : "drop-shadow(0 0 2px rgba(255,255,255,0.3))",
          }}
        />
        <span
          className={`text-2xl font-bold text-[hsl(120,15%,95%)] tabular-nums ${
            animating ? "score-bump" : ""
          }`}
        >
          {count}
        </span>
      </div>
    </div>
  );
}

// ─── GAME OVER MODAL ───────────────────────────────────────────────────────────

interface GameOverModalProps {
  winner: "black" | "white" | "draw";
  scores: { black: number; white: number };
  onPlayAgain: () => void;
}

function GameOverModal({ winner, scores, onPlayAgain }: GameOverModalProps) {
  const winnerLabel =
    winner === "black" ? "You Win!" : winner === "white" ? "AI Wins!" : "Draw!";

  const winnerIcon =
    winner === "black" ? (
      <FaCrown className="text-yellow-400 text-4xl" />
    ) : winner === "white" ? (
      <RiRobot2Fill className="text-[hsl(142,60%,35%)] text-4xl" />
    ) : (
      <TbEqual className="text-[hsl(120,12%,60%)] text-4xl" />
    );

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center modal-backdrop bg-black/60">
      <div className="modal-content bg-[hsl(150,30%,6%)]/95 backdrop-blur-lg border border-[hsl(150,22%,15%)] rounded-2xl p-8 max-w-sm w-full mx-4 shadow-2xl text-center">
        <div className="mb-4 flex justify-center">{winnerIcon}</div>
        <h2 className="text-2xl font-bold text-[hsl(120,15%,95%)] mb-2">
          {winnerLabel}
        </h2>
        <p className="text-[hsl(120,12%,60%)] text-sm mb-6">
          Game has ended. Here are the final scores.
        </p>

        {/* Final Scores */}
        <div className="flex items-center justify-center gap-8 mb-8">
          <div className="flex flex-col items-center gap-1">
            <div className="flex items-center gap-1.5">
              <FaCircle className="text-xs text-gray-800" />
              <span className="text-[hsl(120,12%,60%)] text-xs uppercase">
                You
              </span>
            </div>
            <span className="text-3xl font-bold text-[hsl(120,15%,95%)]">
              {scores.black}
            </span>
          </div>
          <div className="text-[hsl(120,12%,60%)] text-lg font-medium">vs</div>
          <div className="flex flex-col items-center gap-1">
            <div className="flex items-center gap-1.5">
              <FaCircle className="text-xs text-gray-100" />
              <span className="text-[hsl(120,12%,60%)] text-xs uppercase">
                AI
              </span>
            </div>
            <span className="text-3xl font-bold text-[hsl(120,15%,95%)]">
              {scores.white}
            </span>
          </div>
        </div>

        <button
          onClick={onPlayAgain}
          className="w-full flex items-center justify-center gap-2 px-6 py-3 rounded-xl
            bg-[hsl(142,60%,35%)] text-[hsl(120,15%,98%)] font-semibold
            hover:bg-[hsl(142,60%,40%)] active:scale-[0.97]
            transition-all duration-200
            shadow-[0_0_20px_rgba(34,197,94,0.15)]"
        >
          <BsArrowRepeat className="text-lg" />
          Play Again
        </button>
      </div>
    </div>
  );
}
