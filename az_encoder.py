import chess
import numpy as np

PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

QUEEN_DIRS = [
    (1, 0), (1, 1), (0, 1), (-1, 1),
    (-1, 0), (-1, -1), (0, -1), (1, -1),
]

KNIGHT_OFFSETS = [
    (2, 1), (1, 2), (-1, 2), (-2, 1),
    (-2, -1), (-1, -2), (1, -2), (2, -1),
]

UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
UNDERPROMO_DF = [-1, 0, 1]


def encode_board_history(board_history: list[chess.Board]) -> np.ndarray:
    current_board = board_history[-1]
    turn = current_board.turn
    opponent = not turn
    tensor = np.zeros((119, 8, 8), dtype=np.float32)

    for t in range(min(8, len(board_history))):
        board = board_history[-(t + 1)]
        base_plane = t * 14

        for idx, piece_type in enumerate(PIECE_TYPES):
            for sq in board.pieces(piece_type, turn):
                rank = chess.square_rank(sq) if turn == chess.WHITE else 7 - chess.square_rank(sq)
                file = chess.square_file(sq)
                tensor[base_plane + idx, rank, file] = 1.0

            for sq in board.pieces(piece_type, opponent):
                rank = chess.square_rank(sq) if turn == chess.WHITE else 7 - chess.square_rank(sq)
                file = chess.square_file(sq)
                tensor[base_plane + 6 + idx, rank, file] = 1.0

        if board.is_repetition(2):
            tensor[base_plane + 12, :, :] = 1.0
        if board.is_repetition(3):
            tensor[base_plane + 13, :, :] = 1.0

    tensor[112, :, :] = 1.0 if turn == chess.WHITE else 0.0
    tensor[113, :, :] = current_board.fullmove_number / 100.0
    tensor[114, :, :] = float(current_board.has_queenside_castling_rights(turn))
    tensor[115, :, :] = float(current_board.has_kingside_castling_rights(turn))
    tensor[116, :, :] = float(current_board.has_queenside_castling_rights(opponent))
    tensor[117, :, :] = float(current_board.has_kingside_castling_rights(opponent))
    tensor[118, :, :] = current_board.halfmove_clock / 100.0
    return tensor


def move_to_action_idx(move: chess.Move, turn: chess.Color) -> int:
    from_sq = move.from_square
    to_sq = move.to_square

    from_r = chess.square_rank(from_sq) if turn == chess.WHITE else 7 - chess.square_rank(from_sq)
    from_f = chess.square_file(from_sq)
    to_r = chess.square_rank(to_sq) if turn == chess.WHITE else 7 - chess.square_rank(to_sq)
    to_f = chess.square_file(to_sq)

    dr = to_r - from_r
    df = to_f - from_f

    if move.promotion in UNDERPROMO_PIECES:
        piece_idx = UNDERPROMO_PIECES.index(move.promotion)
        dir_idx = UNDERPROMO_DF.index(df)
        plane = 64 + piece_idx * 3 + dir_idx
    elif (dr, df) in KNIGHT_OFFSETS:
        plane = 56 + KNIGHT_OFFSETS.index((dr, df))
    else:
        dist = max(abs(dr), abs(df))
        step_r = 0 if dr == 0 else dr // abs(dr)
        step_f = 0 if df == 0 else df // abs(df)
        dir_idx = QUEEN_DIRS.index((step_r, step_f))
        plane = dir_idx * 7 + (dist - 1)

    return plane * 64 + (from_r * 8 + from_f)


def get_legal_move_mask(board: chess.Board) -> tuple[np.ndarray, dict[int, chess.Move]]:
    mask = np.zeros(4672, dtype=bool)
    idx_to_move = {}
    for move in board.legal_moves:
        idx = move_to_action_idx(move, board.turn)
        mask[idx] = True
        idx_to_move[idx] = move
    return mask, idx_to_move
