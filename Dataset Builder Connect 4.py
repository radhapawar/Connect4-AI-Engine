import numpy as np
import random
import pickle
import time
import os
from multiprocessing import Pool, cpu_count
from collections import Counter

# core game functions (from your notebook)
def update_board(board_temp, color, column):
    board = board_temp.copy()
    colsum = (abs(board[0,column]) + abs(board[1,column]) + abs(board[2,column]) +
              abs(board[3,column]) + abs(board[4,column]) + abs(board[5,column]))
    row = int(5 - colsum)
    if row > -0.5:
        if color == 'plus':
            board[row, column] = 1
        else:
            board[row, column] = -1
    return board


def check_for_win(board, col):
    colsum = (abs(board[0,col]) + abs(board[1,col]) + abs(board[2,col]) +
              abs(board[3,col]) + abs(board[4,col]) + abs(board[5,col]))
    row = int(6 - colsum)
    if row+3 < 6:
        vert = board[row,col] + board[row+1,col] + board[row+2,col] + board[row+3,col]
        if vert == 4: return 'v-plus'
        elif vert == -4: return 'v-minus'
    if col+3 < 7:
        hor = board[row,col] + board[row,col+1] + board[row,col+2] + board[row,col+3]
        if hor == 4: return 'h-plus'
        elif hor == -4: return 'h-minus'
    if col-1 >= 0 and col+2 < 7:
        hor = board[row,col-1] + board[row,col] + board[row,col+1] + board[row,col+2]
        if hor == 4: return 'h-plus'
        elif hor == -4: return 'h-minus'
    if col-2 >= 0 and col+1 < 7:
        hor = board[row,col-2] + board[row,col-1] + board[row,col] + board[row,col+1]
        if hor == 4: return 'h-plus'
        elif hor == -4: return 'h-minus'
    if col-3 >= 0:
        hor = board[row,col-3] + board[row,col-2] + board[row,col-1] + board[row,col]
        if hor == 4: return 'h-plus'
        elif hor == -4: return 'h-minus'
    if row < 3 and col < 4:
        DR = board[row,col] + board[row+1,col+1] + board[row+2,col+2] + board[row+3,col+3]
        if DR == 4: return 'd-plus'
        elif DR == -4: return 'd-minus'
    if row-1 >= 0 and col-1 >= 0 and row+2 < 6 and col+2 < 7:
        DR = board[row-1,col-1] + board[row,col] + board[row+1,col+1] + board[row+2,col+2]
        if DR == 4: return 'd-plus'
        elif DR == -4: return 'd-minus'
    if row-2 >= 0 and col-2 >= 0 and row+1 < 6 and col+1 < 7:
        DR = board[row-2,col-2] + board[row-1,col-1] + board[row,col] + board[row+1,col+1]
        if DR == 4: return 'd-plus'
        elif DR == -4: return 'd-minus'
    if row-3 >= 0 and col-3 >= 0:
        DR = board[row-3,col-3] + board[row-2,col-2] + board[row-1,col-1] + board[row,col]
        if DR == 4: return 'd-plus'
        elif DR == -4: return 'd-minus'
    if row+3 < 6 and col-3 >= 0:
        DL = board[row,col] + board[row+1,col-1] + board[row+2,col-2] + board[row+3,col-3]
        if DL == 4: return 'd-plus'
        elif DL == -4: return 'd-minus'
    if row-1 >= 0 and col+1 < 7 and row+2 < 6 and col-2 >= 0:
        DL = board[row-1,col+1] + board[row,col] + board[row+1,col-1] + board[row+2,col-2]
        if DL == 4: return 'd-plus'
        elif DL == -4: return 'd-minus'
    if row-2 >= 0 and col+2 < 7 and row+1 < 6 and col-1 >= 0:
        DL = board[row-2,col+2] + board[row-1,col+1] + board[row,col] + board[row+1,col-1]
        if DL == 4: return 'd-plus'
        elif DL == -4: return 'd-minus'
    if row-3 >= 0 and col+3 < 7:
        DL = board[row-3,col+3] + board[row-2,col+2] + board[row-1,col+1] + board[row,col]
        if DL == 4: return 'd-plus'
        elif DL == -4: return 'd-minus'
    return 'nobody'


def find_legal(board):
    return [i for i in range(7) if abs(board[0, i]) < 0.1]


def look_for_win(board_, color):
    board_ = board_.copy()
    legal = find_legal(board_)
    for m in legal:
        bt = update_board(board_.copy(), color, m)
        wi = check_for_win(bt, m)
        if wi[2:] == color:
            return m
    return -1


def find_all_nonlosers(board, color):
    opp = 'minus' if color == 'plus' else 'plus'
    legal = find_legal(board)
    poss_boards = [update_board(board, color, l) for l in legal]
    poss_legal = [find_legal(b) for b in poss_boards]
    allowed = []
    for i in range(len(legal)):
        wins = [j for j in poss_legal[i] if check_for_win(update_board(poss_boards[i], opp, j), j) != 'nobody']
        if len(wins) == 0:
            allowed.append(legal[i])
    return allowed


def back_prop(winner, path, color0, md):
    for i in range(len(path)):
        board_temp = path[i]
        md[board_temp][0] += 1
        if winner[2] == color0[0]:
            md[board_temp][1] += 1 if i % 2 == 1 else -1
        elif winner[2] == 'e':  # tie
            pass
        else:
            md[board_temp][1] += -1 if i % 2 == 1 else 1


def rollout(board, next_player):
    winner = 'nobody'
    player = next_player
    while winner == 'nobody':
        legal = find_legal(board)
        if len(legal) == 0:
            return 'tie'
        move = random.choice(legal)
        board = update_board(board, player, move)
        winner = check_for_win(board, move)
        player = 'minus' if player == 'plus' else 'plus'
    return winner


def mcts(board_temp, color0, nsteps):
    board = board_temp.copy()
    winColumn = look_for_win(board, color0)
    if winColumn > -0.5:
        return winColumn
    legal0 = find_all_nonlosers(board, color0)
    if len(legal0) == 0:
        legal0 = find_legal(board)
    mcts_dict = {tuple(board.ravel()): [0, 0]}
    for ijk in range(nsteps):
        color = color0
        winner = 'nobody'
        board_mcts = board.copy()
        path = [tuple(board_mcts.ravel())]
        while winner == 'nobody':
            legal = find_legal(board_mcts)
            if len(legal) == 0:
                winner = 'tie'
                back_prop(winner, path, color0, mcts_dict)
                break
            board_list = []
            for col in legal:
                board_list.append(tuple(update_board(board_mcts, color, col).ravel()))
            for bl in board_list:
                if bl not in mcts_dict:
                    mcts_dict[bl] = [0, 0]
            ucb1 = np.zeros(len(legal))
            for i in range(len(legal)):
                num_denom = mcts_dict[board_list[i]]
                if num_denom[0] == 0:
                    ucb1[i] = 10 * nsteps
                else:
                    ucb1[i] = (num_denom[1] / num_denom[0] +
                               2 * np.sqrt(np.log(mcts_dict[path[-1]][0]) / mcts_dict[board_list[i]][0]))
            chosen = np.argmax(ucb1)
            board_mcts = update_board(board_mcts, color, legal[chosen])
            path.append(tuple(board_mcts.ravel()))
            winner = check_for_win(board_mcts, legal[chosen])
            if winner[2] == color[0]:
                back_prop(winner, path, color0, mcts_dict)
                break
            color = 'minus' if color == 'plus' else 'plus'
            if mcts_dict[tuple(board_mcts.ravel())][0] == 0:
                winner = rollout(board_mcts, color)
                back_prop(winner, path, color0, mcts_dict)
                break
    maxval = -np.inf
    best_col = -1
    for col in legal0:
        board_temp = tuple(update_board(board, color0, col).ravel())
        num_denom = mcts_dict[board_temp]
        if num_denom[0] == 0:
            compare = -np.inf
        else:
            compare = num_denom[1] / num_denom[0]
        if compare > maxval:
            maxval = compare
            best_col = col
    return best_col


#data generate functions
def generate_game_data(mcts_strength=1000, random_moves_start=0, mid_game_random_prob=0.1):
    """
    Play one game using MCTS and collect board/move pairs.
    Records from BOTH players' perspectives, normalized to plus perspective.
    """
    board = np.zeros((6, 7))
    game_data = []
    winner = 'nobody'
    color = 'plus'
    move_count = 0

    while winner == 'nobody':
        legal = find_legal(board)
        if len(legal) == 0:
            break

        move_count += 1

        if move_count <= random_moves_start:
            # Play random move at start — don't record these
            col = random.choice(legal)
            board = update_board(board, color, col)
            winner = check_for_win(board, col)
            color = 'minus' if color == 'plus' else 'plus'
            continue

        # Occasionally play a random non-losing move for diversity (don't record)
        if random.random() < mid_game_random_prob:
            nonlosers = find_all_nonlosers(board, color)
            if len(nonlosers) > 0:
                col = random.choice(nonlosers)
            else:
                col = random.choice(legal)
            board = update_board(board, color, col)
            winner = check_for_win(board, col)
            color = 'minus' if color == 'plus' else 'plus'
            continue

        # Use MCTS to find best move — record this
        best_move = mcts(board, color, mcts_strength)

        # Record board state and recommended move
        # Normalize to plus perspective: if it's minus's turn, flip the board
        if color == 'plus':
            game_data.append((board.copy(), best_move))
        else:
            game_data.append((-board.copy(), best_move))

        # Play the move
        board = update_board(board, color, best_move)
        winner = check_for_win(board, best_move)
        color = 'minus' if color == 'plus' else 'plus'

    return game_data


def worker_generate_batch(args):
    """
    Worker function for multiprocessing.
    Each worker generates a batch of games and returns the data.
    """
    worker_id, num_games, mcts_strength, max_random_start, mid_game_random_prob = args
    
    # Seed each worker differently for diversity
    random.seed(worker_id * 10000 + int(time.time()) % 10000)
    np.random.seed(worker_id * 10000 + int(time.time()) % 10000)
    
    all_data = []
    
    for game_num in range(num_games):
        # Vary random start moves per game
        random_start = random.randint(0, max_random_start)
        
        game_data = generate_game_data(
            mcts_strength=mcts_strength,
            random_moves_start=random_start,
            mid_game_random_prob=mid_game_random_prob
        )
        all_data.extend(game_data)
        
        if (game_num + 1) % 50 == 0:
            print(f"  Worker {worker_id}: Completed {game_num + 1}/{num_games} games, "
                  f"{len(all_data)} samples so far")
    
    print(f"  Worker {worker_id}: DONE — {len(all_data)} total samples from {num_games} games")
    return all_data


def deduplicate_data(all_data):
    """
    Deduplicate board positions. If the same board appears with different
    recommended moves, keep the most frequently recommended move.
    """
    board_moves = {}
    for board, move in all_data:
        key = tuple(board.ravel())
        if key not in board_moves:
            board_moves[key] = []
        board_moves[key].append(move)
    
    # For each unique board, pick the most common move
    unique_data = []
    for key, moves in board_moves.items():
        most_common_move = Counter(moves).most_common(1)[0][0]
        board = np.array(key).reshape(6, 7)
        unique_data.append((board, most_common_move))
    
    return unique_data


def board_to_two_channel(board):
    """Convert 6x7 board to 6x7x2 two-channel format for neural network."""
    two_channel = np.zeros((6, 7, 2))
    two_channel[:, :, 0] = (board > 0).astype(float)   # Red/plus pieces
    two_channel[:, :, 1] = (board < 0).astype(float)   # Yellow/minus pieces
    return two_channel


#main generation pipelines
def generate_large_dataset(
    target_unique=400000,
    num_workers=13,
    mcts_strength=1000,
    max_random_start=8,
    mid_game_random_prob=0.10,
    games_per_worker_batch=500,
    save_dir='data_checkpoints',
    final_filename='connect4_400k.pkl'
):
    """
    Main function to generate a large dataset using parallel workers.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"=" * 60)
    print(f"Connect 4 Data Generation Pipeline")
    print(f"=" * 60)
    print(f"Target unique positions:  {target_unique:,}")
    print(f"Workers:                  {num_workers}")
    print(f"MCTS strength:            {mcts_strength}")
    print(f"Max random start:         {max_random_start}")
    print(f"Mid-game random prob:     {mid_game_random_prob}")
    print(f"Games per worker/round:   {games_per_worker_batch}")
    print(f"=" * 60)
    
    all_data = []
    total_games = 0
    round_num = 0
    start_time = time.time()
    
    # Check for existing checkpoint
    checkpoint_path = os.path.join(save_dir, 'checkpoint.pkl')
    if os.path.exists(checkpoint_path):
        print(f"\nFound checkpoint! Loading...")
        with open(checkpoint_path, 'rb') as f:
            checkpoint = pickle.load(f)
        all_data = checkpoint['all_data']
        total_games = checkpoint['total_games']
        round_num = checkpoint['round_num']
        print(f"Resumed: {len(all_data)} samples, {total_games} games, round {round_num}")
    
    while True:
        round_num += 1
        round_start = time.time()
        
        # Check current unique count
        current_unique = len(set(tuple(b.ravel()) for b, _ in all_data))
        
        if current_unique >= target_unique:
            print(f"\n{'=' * 60}")
            print(f"TARGET REACHED! {current_unique:,} unique positions")
            print(f"{'=' * 60}")
            break
        
        print(f"\n--- Round {round_num} ---")
        print(f"Current: {current_unique:,} unique / {len(all_data):,} total samples")
        print(f"Progress: {current_unique/target_unique*100:.1f}%")
        print(f"Launching {num_workers} workers x {games_per_worker_batch} games each...")
        
        # Prepare worker arguments
        # Vary mcts_strength across workers for more diversity
        worker_args = []
        strengths = [800, 1000, 1000, 1200, 1500]
        for w in range(num_workers):
            strength = strengths[w % len(strengths)]
            worker_args.append((
                w + round_num * 100,  # unique worker_id per round
                games_per_worker_batch,
                strength,
                max_random_start,
                mid_game_random_prob
            ))
        
        # Run workers in parallel
        with Pool(processes=num_workers) as pool:
            results = pool.map(worker_generate_batch, worker_args)
        
        # Collect results
        new_samples = 0
        for result in results:
            all_data.extend(result)
            new_samples += len(result)
        
        total_games += num_workers * games_per_worker_batch
        round_time = time.time() - round_start
        total_time = time.time() - start_time
        
        print(f"Round {round_num}: +{new_samples:,} samples in {round_time:.0f}s")
        print(f"Total: {len(all_data):,} samples, {total_games:,} games, {total_time/60:.1f} min elapsed")
        
        # Save checkpoint every round
        checkpoint = {
            'all_data': all_data,
            'total_games': total_games,
            'round_num': round_num
        }
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)
        print(f"Checkpoint saved.")
    
    #final processing (save as pkl, mirror augmentation, deduplication)
    print(f"\nDeduplicating {len(all_data):,} total samples...")
    unique_data = deduplicate_data(all_data)
    print(f"After dedup: {len(unique_data):,} unique board positions")
    
    # Augment with horizontal mirrors
    print(f"Augmenting with horizontal mirrors...")
    mirrored = []
    for board, move in unique_data:
        mirrored_board = np.flip(board, axis=1).copy()
        mirrored_move = 6 - move
        mirrored.append((mirrored_board, mirrored_move))
    unique_data = deduplicate_data(unique_data + mirrored)
    print(f"After mirror augmentation: {len(unique_data):,} unique board positions")
    
    # Save standard format (6x7 boards) as pkl
    boards_standard = np.array([b for b, _ in unique_data])
    moves = np.array([m for _, m in unique_data])
    
    standard_path = os.path.join(save_dir, final_filename)
    with open(standard_path, 'wb') as f:
        pickle.dump({'boards': boards_standard, 'moves': moves}, f)
    print(f"Saved standard format: {standard_path}")
    
    # Save two-channel format (6x7x2 boards) as pkl
    boards_2ch = np.array([board_to_two_channel(b) for b, _ in unique_data])
    
    twoch_path = os.path.join(save_dir, final_filename.replace('.pkl', '_2channel.pkl'))
    with open(twoch_path, 'wb') as f:
        pickle.dump({'boards': boards_2ch, 'moves': moves}, f)
    print(f"Saved 2-channel format: {twoch_path}")
    
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"COMPLETE!")
    print(f"Unique positions: {len(unique_data):,}")
    print(f"Total games played: {total_games:,}")
    print(f"Total time: {total_time/3600:.1f} hours")
    print(f"{'=' * 60}")
    
    return unique_data


#run
if __name__ == '__main__':
    
    # settings
    NUM_WORKERS = 10              # 10 of 12 cores, leave 2 free for OS and sub functions
    TARGET_UNIQUE = 200_000
    MCTS_STRENGTH = 1500
    MAX_RANDOM_START = 8
    MID_GAME_RANDOM_PROB = 0.10
    GAMES_PER_WORKER = 200

    
    print(f"System has {cpu_count()} CPU cores, using {NUM_WORKERS} workers\n")
    
    data = generate_large_dataset(
        target_unique=TARGET_UNIQUE,
        num_workers=NUM_WORKERS,
        mcts_strength=MCTS_STRENGTH,
        max_random_start=MAX_RANDOM_START,
        mid_game_random_prob=MID_GAME_RANDOM_PROB,
        games_per_worker_batch=GAMES_PER_WORKER,
        save_dir='data_checkpoints',
        final_filename='connect4_400k.pkl'
    )