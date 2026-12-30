"""
Novel Chess – Random Graph variant.
Pieces move along edges of a randomly generated connected graph (~40-70 nodes).
"""

from flask import Flask, request, jsonify, send_from_directory, session
import random, copy, json, sqlite3, os, uuid, time, csv, math, glob

# ── Constants ──────────────────────────────────────────────────────────────────
N_NODES_RANGE  = (40, 70)
K_NEIGHBORS    = 3
MOVEMENT_TYPES = ['walk', 'hop', 'corridor', 'straight']
TYPE_NAMES     = ['Circle', 'Diamond', 'Triangle', 'Square']
MOVEMENT_DESC  = {
    'walk'    : 'walks up to {M} steps (blocked by pieces; captures on contact)',
    'hop'     : 'leaps exactly {M} graph-steps away (jumps over all pieces)',
    'corridor': 'walks up to {M} steps; must stop at junction nodes (3+ edges)',
    'straight': 'walks up to {M} steps; must take the geometrically straightest path at junctions',
}

# ── Graph generation ───────────────────────────────────────────────────────────

def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def generate_graph(n_nodes):
    """Random connected graph: nodes in [0,1]², k-NN edges, connectivity guaranteed."""
    pos = {}
    for min_sep in (0.09, 0.07, 0.05, 0.03, 0.0):
        pos = {}
        for _ in range(n_nodes * 400):
            if len(pos) == n_nodes:
                break
            x = random.uniform(0.05, 0.95)
            y = random.uniform(0.05, 0.95)
            if min_sep == 0.0 or all(_dist((x, y), p) >= min_sep for p in pos.values()):
                pos[str(len(pos))] = [round(x, 4), round(y, 4)]
        if len(pos) == n_nodes:
            break

    keys = list(pos.keys())
    adj  = {k: set() for k in keys}

    for i in keys:
        nbrs = sorted([j for j in keys if j != i], key=lambda j: _dist(pos[i], pos[j]))
        for j in nbrs[:K_NEIGHBORS]:
            adj[i].add(j); adj[j].add(i)

    def components():
        seen, comps = set(), []
        for s in keys:
            if s not in seen:
                comp, stk = [], [s]
                while stk:
                    n = stk.pop()
                    if n not in seen:
                        seen.add(n); comp.append(n); stk.extend(adj[n] - seen)
                comps.append(comp)
        return comps

    while True:
        comps = components()
        if len(comps) == 1:
            break
        c1, c2 = comps[0], comps[1]
        _, a, b = min((_dist(pos[a], pos[b]), a, b) for a in c1 for b in c2)
        adj[a].add(b); adj[b].add(a)

    # Nudge any node that lies nearly on the line between two of its neighbors,
    # which causes one edge to visually overlay two others (collinear triple).
    for _ in range(3):
        for b in keys:
            bx, by = pos[b]
            for a in adj[b]:
                for c in adj[b]:
                    if a >= c or c not in adj[a]:
                        continue
                    ax, ay = pos[a]; cx, cy = pos[c]
                    dx, dy = cx - ax, cy - ay
                    L = math.hypot(dx, dy)
                    if L < 1e-9:
                        continue
                    t = ((bx - ax) * dx + (by - ay) * dy) / (L * L)
                    if not (0.05 < t < 0.95):
                        continue
                    cross = (bx - ax) * dy - (by - ay) * dx
                    perp = abs(cross) / L
                    if perp < 0.03:
                        sign = 1 if cross >= 0 else -1
                        nx, ny = -dy / L, dx / L
                        shift = 0.04 - perp
                        bx = max(0.05, min(0.95, round(bx + sign * nx * shift, 4)))
                        by = max(0.05, min(0.95, round(by + sign * ny * shift, 4)))
                        pos[b] = [bx, by]

    return {'pos': pos, 'adj': {k: sorted(list(v), key=int) for k, v in adj.items()}}


def degree(graph, node):
    return len(graph['adj'][node])


def bfs_distances(graph, start, max_d):
    dist = {start: 0}
    q = [start]
    while q:
        n = q.pop(0)
        if dist[n] < max_d:
            for nb in graph['adj'][n]:
                if nb not in dist:
                    dist[nb] = dist[n] + 1; q.append(nb)
    return dist


def find_bridges(adj):
    """Return set of frozensets {u,v} that are bridges (iterative Tarjan's)."""
    disc = {}; low = {}; bridges = set(); counter = [0]
    for start in adj:
        if start in disc:
            continue
        disc[start] = low[start] = counter[0]; counter[0] += 1
        stack = [(start, None, iter(adj[start]))]
        while stack:
            u, parent, it = stack[-1]
            try:
                v = next(it)
                if v == parent:
                    continue
                if v in disc:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    disc[v] = low[v] = counter[0]; counter[0] += 1
                    stack.append((v, u, iter(adj[v])))
            except StopIteration:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.add(frozenset([p, u]))
    return bridges


def remove_random_edge(graph):
    """Remove one random non-bridge edge (mutates adj). Returns [u,v] or None."""
    adj = graph['adj']
    bridges = find_bridges(adj)
    edges = {frozenset([u, v]) for u, nbs in adj.items() for v in nbs}
    non_bridges = [e for e in edges if e not in bridges]
    if not non_bridges:
        return None
    u, v = tuple(random.choice(non_bridges))
    adj[u] = [x for x in adj[u] if x != v]
    adj[v] = [x for x in adj[v] if x != u]
    return [u, v]


# ── Move generation ────────────────────────────────────────────────────────────

def get_moves(board, key, player, piece_types, move_ranges, graph):
    cell = board.get(key)
    if not cell or cell[0] != player:
        return []

    tid   = str(cell[1])
    mtype = piece_types[tid]
    M     = move_ranges[tid]
    pos   = graph['pos']
    adj   = graph['adj']
    found = set()

    if mtype == 'hop':
        for node, d in bfs_distances(graph, key, M).items():
            if d == M:
                c = board.get(node)
                if c is None or c[0] != player:
                    found.add(node)
        return list(found)

    def angle_dev(prev, curr, nxt):
        dx1, dy1 = pos[curr][0] - pos[prev][0], pos[curr][1] - pos[prev][1]
        dx2, dy2 = pos[nxt][0]  - pos[curr][0], pos[nxt][1]  - pos[curr][1]
        a1, a2   = math.atan2(dy1, dx1), math.atan2(dy2, dx2)
        diff     = (a2 - a1) % (2 * math.pi)
        return min(diff, 2 * math.pi - diff)

    # DFS: (current, prev_or_None, steps_remaining, frozenset_visited)
    stack = [(key, None, M, frozenset([key]))]
    while stack:
        node, prev, left, visited = stack.pop()
        candidates = [n for n in adj[node] if n not in visited]

        if mtype == 'straight' and prev is not None and candidates:
            devs    = [(angle_dev(prev, node, n), n) for n in candidates]
            min_dev = min(d for d, _ in devs)
            candidates = [n for d, n in devs if d <= min_dev + 0.18]  # ~10° tolerance

        for nb in candidates:
            c = board.get(nb)
            if c is not None and c[0] == player:
                continue                      # own piece blocks
            found.add(nb)
            if c is not None:
                continue                      # opponent: capture, don't pass through
            if left > 1:
                if mtype == 'corridor' and degree(graph, nb) >= 3:
                    continue                  # can land at junction but not continue past
                stack.append((nb, node, left - 1, visited | {nb}))

    return list(found)


def all_legal_moves(board, player, piece_types, move_ranges, graph):
    result = []
    for key, cell in board.items():
        if cell and cell[0] == player:
            for dst in get_moves(board, key, player, piece_types, move_ranges, graph):
                result.append((key, dst))
    return result


def has_pieces(board, player):
    return any(c and c[0] == player for c in board.values())


def count_pieces(board):
    w = sum(1 for c in board.values() if c and c[0] == 'white')
    b = sum(1 for c in board.values() if c and c[0] == 'black')
    return w, b


# ── Random game generation ─────────────────────────────────────────────────────

def _build_piece_list(K, N):
    """N pieces: type 0 (Circle) count equals sum of all other types combined.
    Other types distributed as evenly as possible. Same list used for both sides."""
    if K <= 0 or N <= 0:
        return []
    if K == 1:
        return [0] * N
    n_circle = N // 2
    n_others = N - n_circle
    base     = n_others // (K - 1)
    extra    = n_others % (K - 1)
    types    = [0] * n_circle
    for i in range(1, K):
        types.extend([i] * (base + (1 if i - 1 < extra else 0)))
    return types


def new_random_game():
    n_nodes = random.randint(*N_NODES_RANGE)
    graph   = generate_graph(n_nodes)
    nodes   = list(graph['pos'].keys())

    K           = random.randint(1, 4)
    piece_types = {str(i): random.choice(MOVEMENT_TYPES) for i in range(K)}
    move_ranges = {str(i): random.randint(1, 5)          for i in range(K)}

    N         = random.randint(4, min(14, n_nodes // 4))
    positions = random.sample(nodes, 2 * N)
    random.shuffle(positions)

    board = {}
    for node in positions[:N]:
        board[node] = ['white', random.randint(0, K - 1)]
    for node in positions[N:]:
        board[node] = ['black', random.randint(0, K - 1)]

    params = {'K': K, 'N': N, 'n_nodes': n_nodes, 'graph': graph}
    return board, piece_types, move_ranges, params


def build_rules_lines(piece_types, move_ranges, params):
    K, N, n = params['K'], params['N'], params['n_nodes']
    lines = [
        f'Random graph  ·  {n} nodes  ·  {N} pieces per side  ·  {K} piece type(s)',
        'Goal: capture ALL opponent pieces.  Pieces start randomly placed.',
    ]
    for tid_s, mv in piece_types.items():
        M = move_ranges[tid_s]
        lines.append(f'  {TYPE_NAMES[int(tid_s)]}: {MOVEMENT_DESC[mv].format(M=M)}')
    return lines


# ── Flask app ──────────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder='static')
app.secret_key = 'novel-chess-secret-key-2024'

_games: dict = {}

DB       = os.path.join(os.path.dirname(__file__), 'novel_chess_data.db')
LOGS_DIR = os.path.join(os.path.dirname(__file__), 'game_logs')
os.makedirs(LOGS_DIR, exist_ok=True)

# ── Config & fixed graph ────────────────────────────────────────────────────────

CONFIG_FILE      = os.path.join(os.path.dirname(__file__), 'config.json')
FIXED_GRAPH_FILE = os.path.join(os.path.dirname(__file__), 'fixed_graph.json')


def _load_config():
    with open(CONFIG_FILE, encoding='utf-8') as f:
        c = json.load(f)
    return {
        'piece_types':     {str(k): v      for k, v in c['piece_types'].items()},
        'move_ranges':     {str(k): int(v) for k, v in c['move_ranges'].items()},
        'n_pieces':        int(c.get('n_pieces', 8)),
        'n_nodes':         int(c.get('n_nodes', 50)),
        'randomize_graph': bool(c.get('randomize_graph', False)),
        'randomize_board': bool(c.get('randomize_board', True)),
        'gui_mode':        c.get('gui_mode', 'closed'),   # 'closed' or 'open'
        'max_games':       int(c.get('max_games', 10)),
        'shrink_graph':    bool(c.get('shrink_graph', False)),
    }


def _get_fixed_graph(cfg):
    """Return the persistent fixed graph, creating fixed_graph.json if needed.
    Returns None when randomize_graph is true."""
    if cfg['randomize_graph']:
        return None
    if os.path.exists(FIXED_GRAPH_FILE):
        with open(FIXED_GRAPH_FILE, encoding='utf-8') as f:
            return json.load(f)
    g = generate_graph(cfg['n_nodes'])
    with open(FIXED_GRAPH_FILE, 'w', encoding='utf-8') as f:
        json.dump(g, f)
    print(f'Generated new fixed graph ({len(g["pos"])} nodes) → {FIXED_GRAPH_FILE}')
    return g


_config      = _load_config()
_fixed_graph = _get_fixed_graph(_config)

_CSV_HEADERS = [
    'event_type',   # 'move' or 'touch'
    'timestamp', 'game_id', 'session_id', 'move_number', 'player',
    'piece_shape', 'from_node', 'to_node',
    'capture', 'pieces_remaining_gold', 'pieces_remaining_blue',
    'outcome', 'rule_K', 'rule_N', 'rule_n_nodes', 'rule_piece_types',
    'margin',       # pieces_remaining_gold - pieces_remaining_blue after this event (last row = final margin)
]


def _ensure_participant(prolific_id=None):
    if 'pid' not in session:
        if prolific_id:
            # Sanitise: keep only alphanumeric/hyphen/underscore chars
            safe = ''.join(c for c in prolific_id if c.isalnum() or c in '-_')[:64]
            session['pid'] = safe if safe else str(uuid.uuid4()).replace('-', '')[:8].upper()
        else:
            session['pid'] = str(uuid.uuid4()).replace('-', '')[:8].upper()
    pid    = session['pid']
    folder = os.path.join(LOGS_DIR, f'P-{pid}')
    os.makedirs(folder, exist_ok=True)
    return pid, folder


def _next_game_number(folder):
    existing = glob.glob(os.path.join(folder, 'game_*.csv'))
    return len(existing) + 1


def _session_complete(g):
    folder = g.get('participant_folder', '')
    if not folder:
        return False
    games_played = len(glob.glob(os.path.join(folder, 'game_*.csv')))
    return games_played >= _config['max_games']


def _ensure_csv(path):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(_CSV_HEADERS)


def _rule_summary(piece_types, move_ranges):
    return ','.join(f'{TYPE_NAMES[int(t)]}={mv}/{move_ranges[t]}'
                    for t, mv in piece_types.items())


def _write_csv_row(path, row):
    with open(path, 'a', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(row)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def _csv_rule_tail(g):
    return [g['params']['K'], g['params']['N'], g['params']['n_nodes'],
            _rule_summary(g['piece_types'], g['move_ranges'])]


def _append_csv_row(game_id, g, player, from_key, to_key, captured, outcome):
    piece   = g['board'].get(to_key)
    shape   = TYPE_NAMES[piece[1]] if piece else '?'
    cap_shp = TYPE_NAMES[captured[1]] if captured else 'none'
    w, b    = count_pieces(g['board'])
    row = [
        'move',
        time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        game_id, g['session_id'], len(g['events']),
        'gold' if player == 'white' else 'blue',
        shape, from_key, to_key,
        cap_shp, w, b, outcome,
    ] + _csv_rule_tail(g) + [w - b]
    _write_csv_row(g['csv_path'], row)


def _append_touch_row(game_id, g, key, piece):
    w, b  = count_pieces(g['board'])
    shape = TYPE_NAMES[piece[1]]
    row = [
        'touch',
        time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        game_id, g['session_id'], len(g['events']),
        'gold' if piece[0] == 'white' else 'blue',
        shape, key, '',   # to_node empty for touches
        '', w, b, '',     # capture / outcome empty for touches
    ] + _csv_rule_tail(g) + [w - b]
    _write_csv_row(g['csv_path'], row)


def _init_db():
    con = sqlite3.connect(DB)
    con.execute('''CREATE TABLE IF NOT EXISTS games (
        game_id    TEXT PRIMARY KEY,
        session_id TEXT,
        created_at REAL,
        piece_types TEXT,
        move_ranges TEXT,
        params      TEXT,
        init_board  TEXT,
        outcome     TEXT DEFAULT '',
        events      TEXT DEFAULT '[]'
    )''')
    con.commit(); con.close()


_init_db()


def _save(game_id):
    g = _games.get(game_id)
    if not g: return
    con = sqlite3.connect(DB)
    con.execute('''INSERT OR REPLACE INTO games
        (game_id,session_id,created_at,piece_types,move_ranges,params,init_board,outcome,events)
        VALUES (?,?,?,?,?,?,?,?,?)''', (
        game_id, g['session_id'], g['created_at'],
        json.dumps(g['piece_types']), json.dumps(g['move_ranges']),
        json.dumps(g['params']),      json.dumps(g['init_board']),
        g['outcome'],                 json.dumps(g['events']),
    ))
    con.commit(); con.close()




@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/api/config')
def api_config_info():
    # Re-read from disk each time so gui_mode changes take effect without restart
    try:
        with open(CONFIG_FILE, encoding='utf-8') as f:
            gui_mode = json.load(f).get('gui_mode', 'closed')
    except Exception:
        gui_mode = 'closed'
    return jsonify(gui_mode=gui_mode, shrink_graph=_config['shrink_graph'])


@app.route('/api/new_game', methods=['POST'])
def api_new_game():
    pid, folder = _ensure_participant()
    body = request.json or {}

    if body.get('random_rules'):
        # Open-mode "New Rules": fully random rules + new random graph
        board, piece_types, move_ranges, params = new_random_game()
        is_fixed = False
    else:
        # Use rules from config.json
        piece_types = _config['piece_types']
        move_ranges = _config['move_ranges']
        K           = len(piece_types)
        N           = _config['n_pieces']

        if _fixed_graph is not None:
            graph    = _fixed_graph
            is_fixed = True
        else:
            # Random-graph mode: optionally reuse graph from a prior game
            from_gid = body.get('from_game_id')
            graph    = None
            if from_gid:
                src = _games.get(from_gid)
                if src:
                    graph = src['graph']
                else:
                    con = sqlite3.connect(DB)
                    row = con.execute('SELECT params FROM games WHERE game_id=?',
                                      (from_gid,)).fetchone()
                    con.close()
                    if row:
                        graph = json.loads(row[0])['graph']
            if graph is None:
                graph = generate_graph(_config['n_nodes'])
            is_fixed = False

        n_nodes            = len(graph['pos'])
        initial_board_path = os.path.join(folder, 'initial_board.json')
        if not _config['randomize_board'] and os.path.exists(initial_board_path):
            with open(initial_board_path, encoding='utf-8') as f:
                board = json.load(f)
        else:
            nodes     = list(graph['pos'].keys())
            positions = random.sample(nodes, 2 * N)
            random.shuffle(positions)
            board = {}
            white_types = _build_piece_list(K, N); random.shuffle(white_types)
            black_types = _build_piece_list(K, N); random.shuffle(black_types)
            for node, t in zip(positions[:N], white_types):
                board[node] = ['white', t]
            for node, t in zip(positions[N:], black_types):
                board[node] = ['black', t]
            if not _config['randomize_board']:
                with open(initial_board_path, 'w', encoding='utf-8') as f:
                    json.dump(board, f)
        params = {'K': K, 'N': N, 'n_nodes': n_nodes, 'graph': graph}

    # Shrinking variant needs a per-game graph copy so edge removal is isolated
    if _config['shrink_graph']:
        game_graph = copy.deepcopy(params['graph'])
        params = dict(params, graph=game_graph)

    gid        = str(uuid.uuid4())
    created_at = time.time()
    game_num   = _next_game_number(folder)
    csv_path   = os.path.join(folder, f'game_{game_num:03d}.csv')
    _ensure_csv(csv_path)
    _games[gid] = dict(
        session_id=pid, created_at=created_at,
        board=board, init_board=copy.deepcopy(board),
        piece_types=piece_types, move_ranges=move_ranges, params=params,
        graph=params['graph'],
        game_over=False, outcome='', events=[], csv_path=csv_path,
        participant_folder=folder,
    )
    _save(gid)
    w, b = count_pieces(board)
    return jsonify(dict(
        game_id=gid, board=board,
        piece_types=piece_types, move_ranges=move_ranges, params=params,
        rules_lines=build_rules_lines(piece_types, move_ranges, params),
        white_count=w, black_count=b,
        graph_fixed=is_fixed,
        participant_id=pid,
        game_number=game_num,
        max_games=_config['max_games'],
    ))


@app.route('/api/legal_moves')
def api_legal_moves():
    gid    = request.args.get('game_id')
    key    = request.args.get('key')
    player = request.args.get('player', 'white')  # 'white' or 'black'
    g      = _games.get(gid)
    if not g or g['game_over']:
        return jsonify(moves=[])
    cell = g['board'].get(key)
    if not cell or cell[0] != player:
        return jsonify(moves=[])
    return jsonify(moves=get_moves(
        g['board'], key, player, g['piece_types'], g['move_ranges'], g['graph']))


@app.route('/api/touch', methods=['POST'])
def api_touch():
    d   = request.json or {}
    gid = d.get('game_id')
    key = d.get('key')
    g   = _games.get(gid)
    if not g:
        return jsonify(ok=False), 404
    piece = g['board'].get(key)
    if not piece:
        return jsonify(ok=False), 400
    _append_touch_row(gid, g, key, piece)
    return jsonify(ok=True)


@app.route('/api/move', methods=['POST'])
def api_move():
    d                = request.json
    gid              = d['game_id']
    from_key, to_key = d['from_key'], d['to_key']
    g = _games.get(gid)
    if not g:
        return jsonify(error='game not found'), 404
    if g['game_over']:
        return jsonify(error='game already over'), 400

    board = g['board']
    legal = get_moves(board, from_key, 'white', g['piece_types'], g['move_ranges'], g['graph'])
    if to_key not in legal:
        return jsonify(error='illegal move'), 400

    cap_h         = copy.deepcopy(board.get(to_key))
    board[to_key] = board[from_key]
    del board[from_key]
    g['events'].append(dict(player='white', from_key=from_key, to_key=to_key,
                            captured=cap_h, t=time.time()))

    w, b = count_pieces(board)
    out  = dict(board=board, white_count=w, black_count=b,
                human_move=dict(from_key=from_key, to_key=to_key, captured=cap_h),
                computer_move=None, game_over=False, winner=None, session_complete=False)
    removed_edges = []

    if not has_pieces(board, 'black'):
        g['game_over'] = True; g['outcome'] = 'gold_wins'
        out.update(game_over=True, winner='white', session_complete=_session_complete(g),
                   adj=g['graph']['adj'], removed_edges=removed_edges)
        _append_csv_row(gid, g, 'white', from_key, to_key, cap_h, 'gold_wins')
        _save(gid); return jsonify(out)

    _append_csv_row(gid, g, 'white', from_key, to_key, cap_h, '')

    if _config['shrink_graph']:
        removed = remove_random_edge(g['graph'])
        if removed:
            removed_edges.append(removed)
    adj_mid = {k: list(v) for k, v in g['graph']['adj'].items()}  # copy before blue's removal

    moves = all_legal_moves(board, 'black', g['piece_types'], g['move_ranges'], g['graph'])
    if not moves:
        g['game_over'] = True; g['outcome'] = 'blue_no_moves'
        out.update(game_over=True, winner='white', reason='Blue has no legal moves',
                   session_complete=_session_complete(g),
                   adj=g['graph']['adj'], removed_edges=removed_edges)
        _save(gid); return jsonify(out)

    captures     = [(fk, tk) for fk, tk in moves if board.get(tk)]
    cfk, ctk     = random.choice(captures if captures else moves)
    cap_c        = copy.deepcopy(board.get(ctk))
    board[ctk]   = board[cfk]
    del board[cfk]
    g['events'].append(dict(player='black', from_key=cfk, to_key=ctk,
                            captured=cap_c, t=time.time()))

    w, b = count_pieces(board)
    out.update(board=board, white_count=w, black_count=b,
               computer_move=dict(from_key=cfk, to_key=ctk, captured=cap_c))

    if not has_pieces(board, 'white'):
        g['game_over'] = True; g['outcome'] = 'blue_wins'
        out.update(game_over=True, winner='black', session_complete=_session_complete(g))
        _append_csv_row(gid, g, 'black', cfk, ctk, cap_c, 'blue_wins')
    else:
        _append_csv_row(gid, g, 'black', cfk, ctk, cap_c, '')
        if _config['shrink_graph']:
            removed = remove_random_edge(g['graph'])
            if removed:
                removed_edges.append(removed)

    out.update(adj=g['graph']['adj'], adj_mid=adj_mid, removed_edges=removed_edges)
    _save(gid); return jsonify(out)


@app.route('/api/strategy', methods=['POST'])
def api_strategy():
    pid, folder = _ensure_participant()
    strategy = (request.json or {}).get('strategy', '').strip()
    summary_path = os.path.join(folder, 'summary.csv')
    write_header = not os.path.exists(summary_path)
    with open(summary_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(['participant_id', 'timestamp', 'subject_strategy'])
        w.writerow([pid, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), strategy])
    return jsonify(ok=True)


@app.route('/api/debrief', methods=['POST'])
def api_debrief():
    pid, folder = _ensure_participant()
    data = request.json or {}
    age       = str(data.get('age', '')).strip()
    gender    = str(data.get('gender', '')).strip()
    education = str(data.get('education', '')).strip()
    games     = str(data.get('games', '')).strip()
    debrief_path = os.path.join(folder, 'debrief.csv')
    write_header = not os.path.exists(debrief_path)
    with open(debrief_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(['participant_id', 'timestamp', 'age', 'gender', 'education', 'games'])
        w.writerow([pid, time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    age, gender, education, games])
    return jsonify(ok=True)


@app.route('/api/history')
def api_history():
    prolific_id = request.args.get('prolific_id', '').strip() or None
    pid, _ = _ensure_participant(prolific_id)
    con  = sqlite3.connect(DB)
    rows = con.execute(
        'SELECT game_id,created_at,piece_types,move_ranges,params,outcome '
        'FROM games WHERE session_id=? ORDER BY created_at DESC LIMIT 20', (pid,)
    ).fetchall()
    con.close()
    games = []
    for gid, created_at, pt_j, mr_j, pa_j, outcome in rows:
        pt = json.loads(pt_j); mr = json.loads(mr_j); pa = json.loads(pa_j)
        games.append(dict(game_id=gid, created_at=created_at, outcome=outcome,
                          piece_types=pt, move_ranges=mr, params=pa,
                          rules_lines=build_rules_lines(pt, mr, pa)))
    try:
        with open(CONFIG_FILE, encoding='utf-8') as f:
            gui_mode = json.load(f).get('gui_mode', 'closed')
    except Exception:
        gui_mode = 'closed'
    return jsonify(games=games, gui_mode=gui_mode, participant_id=pid)


@app.route('/api/load_game', methods=['POST'])
def api_load_game():
    src_gid     = request.json['game_id']
    pid, folder = _ensure_participant()
    con         = sqlite3.connect(DB)
    row         = con.execute(
        'SELECT piece_types,move_ranges,params,init_board FROM games WHERE game_id=?',
        (src_gid,)
    ).fetchone()
    con.close()
    if not row:
        return jsonify(error='not found'), 404
    pt = json.loads(row[0]); mr = json.loads(row[1])
    pa = json.loads(row[2]); ib = json.loads(row[3])

    gid        = str(uuid.uuid4())
    created_at = time.time()
    game_num   = _next_game_number(folder)
    csv_path   = os.path.join(folder, f'game_{game_num:03d}.csv')
    _ensure_csv(csv_path)
    _games[gid] = dict(
        session_id=pid, created_at=created_at,
        board=copy.deepcopy(ib), init_board=copy.deepcopy(ib),
        piece_types=pt, move_ranges=mr, params=pa,
        graph=pa['graph'],
        game_over=False, outcome='', events=[], csv_path=csv_path,
    )
    _save(gid)
    w, b = count_pieces(ib)
    return jsonify(dict(
        game_id=gid, board=ib,
        piece_types=pt, move_ranges=mr, params=pa,
        rules_lines=build_rules_lines(pt, mr, pa),
        white_count=w, black_count=b,
    ))


if __name__ == '__main__':
    _init_db()
    port = int(os.environ.get('PORT', 5000))
    print(f'Starting Novel Chess – Random Graph at http://127.0.0.1:{port}')
    print(f'Game logs: {LOGS_DIR}')
    app.run(debug=True, port=port, host='127.0.0.1')
