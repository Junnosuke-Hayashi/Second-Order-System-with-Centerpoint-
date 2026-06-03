import time
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Point
import random
import math
from scipy.spatial import ConvexHull 
import matplotlib.patches as patches

# 作成したクラスのインポート
from Robot.faultFreeRobotSecond import FaultFreeRobot  # 先ほど完成させた同期更新版のファイル名に合わせてください
from Robot.dynamicFaultyRobot import MoveAwayFaultyRobot, OsciallateFaultyRobot

# --- シミュレーション設定 ---
# ネットワーク条件
NUM_AGENTS = 8          # 全エージェント数
NUM_FAULTY = 1           # 敵対的エージェントの数
F_PARAM = 1              # アルゴリズムが想定する最大故障数 (F)
Faulty_rate = 0        # 敵対的エージェントのうち、Oscillateタイプの割合
seed_pos = 9             # 乱数シード (再現性のため)
seed_network = 21          # ネットワーク生成の乱数シード (再現性のため)
CLUSTER_SIZE = 4  # ダンベル型グラフの各クラスターのサイズ
NUM_BRIDGE = 1           # ダンベル型グラフの橋渡し

# 収束条件
EPSILON_POS = 0.1        # 位置の収束閾値
EPSILON_VEL = 0.05       # 速度の収束閾値
MAX_STEPS = 400         # タイムアウト

# 制御パラメータ
DT = 0.1                 # 微小時間 (dt)
KP = 5                # 位置ゲイン
KD = 15                 # 速度減衰ゲイン (alpha)
METHOD = "center"        # "center" または "dp_msr" を指定

def check_convergence(normal_robots):
    """重心からの距離と速度に基づいて収束を判定する(仕様B)"""
    if not normal_robots:
        return False
    
    # 正常エージェントの重心を計算
    positions = [r.getPos() for r in normal_robots]
    avg_x = sum(p.x for p in positions) / len(positions)
    avg_y = sum(p.y for p in positions) / len(positions)
    centroid = Point(avg_x, avg_y)

    # 全員が重心から一定距離内、かつ速度が一定値以下かチェック
    for r in normal_robots:
        dist_to_centroid = r.getPos().distance(centroid)
        vel_mag = math.sqrt(r.getVel().x**2 + r.getVel().y**2)
        
        if dist_to_centroid > EPSILON_POS or vel_mag > EPSILON_VEL:
            return False
    return True

def generate_dumbbell_graph(cluster_size, num_bridge_edges, seed=None):
    """
    2つの密な集団（完全グラフ）が、少数のエッジで繋がれたダンベル型グラフを生成する。
    
    :param cluster_size: 1つの集団（クラスター）あたりのノード数
    :param num_bridge_edges: 2つの集団を繋ぐ「橋渡しエッジ」の数
    :param seed: 乱数シード（再現性のため）
    :return: NetworkXグラフオブジェクト
    """
    if seed is not None:
        random.seed(seed)
        
    # 1. 2つの完全グラフ（すべてのノードがお互いに接続された密な集団）を生成
    G1 = nx.complete_graph(cluster_size)
    G2 = nx.complete_graph(cluster_size)
    
    # 2. G2のノードIDがG1と被らないようにずらす (例: 0~6 -> 7~13)
    mapping = {i: i + cluster_size for i in G2.nodes()}
    G2 = nx.relabel_nodes(G2, mapping)
    
    # 3. 2つのグラフを結合（この時点では繋がっていない2つの孤島）
    G = nx.compose(G1, G2)
    
    # 4. 2つの集団を繋ぐ「橋渡しエッジ」をランダムに追加
    nodes_G1 = list(G1.nodes())
    nodes_G2 = list(G2.nodes())
    
    bridges_added = 0
    max_bridges = cluster_size * cluster_size  # 理論上の最大橋渡しエッジ数
    actual_target_bridges = min(num_bridge_edges, max_bridges)
    
    while bridges_added < actual_target_bridges:
        for i in nodes_G1:
            G.add_edge(i, i+cluster_size) # 対応するノード同士を繋ぐ（例: 0-7, 1-8, ...）
            G.add_edge(i+cluster_size, i)
        bridges_added += 1
    return G

def main():
    # --- 全体の実行時間計測開始 ---
    overall_start_time = time.time()

    # 1. 通信グラフの生成 (NetworkX)
    # レジリエンスを持たせるためにはグラフが密である（k-ロバストである）必要があります。
    # 今回は簡単な検証のため、全員が繋がっている完全グラフに近いランダムグラフを生成します。
    # G = nx.complete_graph(NUM_AGENTS) # 完全グラフの場合
    # G = nx.random_regular_graph(d=6, n=NUM_AGENTS,seed=seed_network) # 各ノードが6個の近傍を持つグラフ
    G = generate_dumbbell_graph(cluster_size=CLUSTER_SIZE, num_bridge_edges=NUM_BRIDGE) # ダンベル型グラフの場合

    # 2. エージェントの初期化
    all_robots = []
    normal_robots = []
    faulty_robots = []

    converged = False

    # シードを固定して再現性を確保
    random.seed(seed_pos)

    # 敵対的ノードのIDをランダムに決定
    #faulty_ids = random.sample(range(NUM_AGENTS), NUM_FAULTY)
    faulty_ids = [0] # 敵対的ノードを固定する場合はここをコメントアウトして直接指定

    for i in range(NUM_AGENTS):
        # 初期位置 ([-10, 10] のランダム) と 初期速度 ([-2, 2] のランダム)
        init_pos = Point(random.uniform(-10, 10), random.uniform(-10, 10))
        # 集団を二つに分割して配置
        if(i < NUM_AGENTS//2):
            init_pos = Point(random.uniform(-10, 10), random.uniform(-10, 10))
        else:
            init_pos = Point(random.uniform(-10, 10), random.uniform(-10, 10))

        init_vel = Point(0,0)
        
        # NetworkX から近傍のIDリストを取得
        neighbor_ids = list(G.neighbors(i))

        if i in faulty_ids:
            # 敵対的エージェントの生成 (例としてMoveAwayタイプとOscillateを半分ずつ)
            init_pos = Point(-5, 5) if i % 2 == 0 else Point(9, 9) # 敵対的エージェントは端に配置してみる
            if random.random() > Faulty_rate:
                robot = MoveAwayFaultyRobot(init_pos)
            else:
                robot = OsciallateFaultyRobot(init_pos)
            robot.rid = i
            faulty_robots.append(robot)
            all_robots.append(robot)
        else:
            # 正常エージェントの生成
            robot = FaultFreeRobot(
                rid=i, 
                pos=init_pos, 
                vel=init_vel, 
                neighbor_ids=neighbor_ids, 
                Kp=KP, 
                Kd=KD, 
                dt=DT, 
                F=F_PARAM
            )
            normal_robots.append(robot)
            all_robots.append(robot)

    # 描画の準備
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))

    # シミュレーション開始前の正常エージェントの初期位置から凸包を計算
    init_normal_positions = np.array([[r.getPos().x, r.getPos().y] for r in normal_robots])
    initial_hull = None
    if len(init_normal_positions) >= 3: # 凸包を計算するには最低3点必要
        initial_hull = ConvexHull(init_normal_positions)

    # --- ループの純粋な計算時間を測る場合はここでも計測可能 ---
    loop_start_time = time.time()

    # 3. シミュレーションループ (同期更新)
    for step in range(MAX_STEPS):
        # --- A. 現在の全エージェントの状態を取得 ---
        # 敵対的エージェントは速度(vel)を持たないクラスなので、ダミーとして 0 をセット
        robots_info = {}
        for r in all_robots:
            if hasattr(r, 'getVel'):
                vel = r.getVel()
            else:
                vel = Point(0, 0)
            robots_info[r.rid] = {'pos': r.getPos(), 'vel': vel}

        # 収束判定
        if check_convergence(normal_robots):
            converged = True
            print("収束点の位置（一つのエージェントの位置で代用）:", normal_robots[0].getPos())
            break

        # --- B. 計算フェーズ (正常エージェントのみ) ---
        for r in normal_robots:
            r.computeNextState(robots_info, method=METHOD)

        # --- C. 更新フェーズ ---
        # 正常エージェントの位置を一斉に更新
        for r in normal_robots:
            r.applyUpdate()
        
        # 敵対的エージェントの位置を更新
        for r in faulty_robots:
            if isinstance(r, MoveAwayFaultyRobot):
                r.updatePos(step) # stepを引数にとるか実装に合わせて調整
            elif isinstance(r, OsciallateFaultyRobot):
                r.updatePos(step)

        # --- D. 描画フェーズ ---
        ax.clear()
        ax.set_xlim(-15, 15)
        ax.set_ylim(-15, 15)
        ax.set_title(f"Step {step} | Method: {METHOD} | Faulty: {NUM_FAULTY}")

        # 初期位置の凸包の描画 (背景として薄く表示)
        if initial_hull is not None:
            # 凸包の頂点座標を取得
            hull_points = init_normal_positions[initial_hull.vertices]
            # ポリゴンを作成 (水色で薄く塗りつぶし、青い破線の枠)
            poly = patches.Polygon(hull_points, facecolor='cyan', edgecolor='blue', alpha=0.1, linestyle='--')
            ax.add_patch(poly)
        
        # エッジ(通信)の描画
        for edge in G.edges():
            p1 = robots_info[edge[0]]['pos']
            p2 = robots_info[edge[1]]['pos']
            ax.plot([p1.x, p2.x], [p1.y, p2.y], 'gray', alpha=0.2)

        # 正常エージェントの描画 (青色)
        for r in normal_robots:
            ax.plot(r.getPos().x, r.getPos().y, 'bo', markersize=6)
        
        # 敵対的エージェントの描画 (赤色・バツ印)
        for r in faulty_robots:
            ax.plot(r.getPos().x, r.getPos().y, 'rx', markersize=8, markeredgewidth=2)

        plt.pause(0.01)

    plt.ioff()
    plt.show()
    # --- 計測終了 ---
    overall_end_time = time.time()
    total_duration = overall_end_time - overall_start_time
    loop_duration = overall_end_time - loop_start_time

    print("-" * 30)
    print(f"シミュレーション完了")
    if converged:
        print(f"収束に成功！ステップ数: {step}")
    else:
        print(f"収束失敗")
    print(f"純粋なループ実行時間: {loop_duration:.4f} 秒")
    print(f"全ステップ実行合計時間 (I/O含む): {total_duration:.4f} 秒")
    print(f"1ステップあたりの平均時間: {total_duration/step:.4f} 秒")
    print("-" * 30)


if __name__ == '__main__':
    main()