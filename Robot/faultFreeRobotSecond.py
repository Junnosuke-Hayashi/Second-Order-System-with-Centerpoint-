import math
import numpy as np
from shapely.geometry import Point
from centerpoint.Centerpoint import *

class FaultFreeRobot:
    def __init__(self, rid, pos, vel, neighbor_ids, Kp, Kd, dt, F=1):
        self.rid = rid                 # エージェントID
        self._pos = pos                # 初期位置 (Pointオブジェクト)
        self._vel = vel                # 初期速度 (Pointオブジェクト)
        self.neighbor_ids = neighbor_ids # NetworkXから得た近傍のIDリスト
        self.Kp = Kp                   # 位置への引力ゲイン
        self.Kd = Kd                   # 速度減衰ゲイン (論文の α)
        self.dt = dt                   # 微小時間
        self.F = F                     # 想定される敵対的ノードの最大数 (DP-MSR用)
        
        # 同期更新用の一時保存変数
        self.next_pos = None
        self.next_vel = None

    # --- 1. 次のステップの状態を計算する（まだ更新はしない） ---
    def computeNextState(self, robots_info, method="center"):
        # 近傍の位置情報を取得 {id: (Point_pos, Point_vel)}
        neighbors_pos = [robots_info[nid]['pos'] for nid in self.neighbor_ids]

        if method == "dp_msr":
            tar_x, tar_y = self.get_dp_msr_target(neighbors_pos)
        elif method == "center":
            tar_x, tar_y = self.get_centerpoint_target(neighbors_pos)
        else:
            tar_x, tar_y = self._pos.x, self._pos.y

        # PD制御則による入力の計算: u = Kp * (target - pos) - Kd * vel
        ux = self.Kp * (tar_x - self._pos.x) - self.Kd * self._vel.x
        uy = self.Kp * (tar_y - self._pos.y) - self.Kd * self._vel.y

        #数値計算1 シンプレクティック積分
        # 1. まず「速度」を先に更新する
        # next_vx = self._vel.x + ux * self.dt
        # next_vy = self._vel.y + uy * self.dt
        
        # # 2. その「更新された後の新しい速度」を使って「位置」を更新する
        # next_x = self._pos.x + next_vx * self.dt
        # next_y = self._pos.y + next_vy * self.dt

        # #数値計算2 ゼロ次ホールド(厳密な離散化)による状態の更新計算
        next_vx = self._vel.x + ux * self.dt
        next_vy = self._vel.y + uy * self.dt
        next_x = self._pos.x + self._vel.x * self.dt + 0.5 * ux * (self.dt ** 2)
        next_y = self._pos.y + self._vel.y * self.dt + 0.5 * uy * (self.dt ** 2)

        # 一時変数に保存
        self.next_vel = Point(next_vx, next_vy)
        self.next_pos = Point(next_x, next_y)

    # --- 2. 全員の計算が終わった後に一斉に呼ばれる関数 ---
    def applyUpdate(self):
        if self.next_pos is not None and self.next_vel is not None:
            self._pos = self.next_pos
            self._vel = self.next_vel

    # --- 手法A: DP-MSRアルゴリズム (各次元で独立) ---
    def get_dp_msr_target(self, neighbors_pos):
        x_vals = [p.x for p in neighbors_pos]
        y_vals = [p.y for p in neighbors_pos]

        target_x = self._filter_1d_msr(self._pos.x, x_vals)
        target_y = self._filter_1d_msr(self._pos.y, y_vals)

        return target_x, target_y

    def _filter_1d_msr(self, my_val, neighbor_vals):
        larger = sorted([v for v in neighbor_vals if v > my_val])
        smaller = sorted([v for v in neighbor_vals if v < my_val])
        equal = [v for v in neighbor_vals if v == my_val]

        # 大きい方から最大F個削除
        if len(larger) > self.F:
            larger = larger[:-self.F]
        else:
            larger = []

        # 小さい方から最大F個削除
        if len(smaller) > self.F:
            smaller = smaller[self.F:]
        else:
            smaller = []

        # 残った近傍の値を統合
        remaining = larger + smaller + equal

        if len(remaining) == 0:
            return my_val
        return sum(remaining) / len(remaining)

    # --- 手法B: 中心点アルゴリズム (2次元まとめて) ---
    def get_centerpoint_target(self, neighbors_pos):
        if len(neighbors_pos) == 0:
            return self._pos.x, self._pos.y

        cp = Centerpoint()
        try:
            # 2次元空間上で中心点を計算
            center = cp.reduce_then_get_centerpoint(neighbors_pos)
            if center is not None:
                return center.x, center.y
        except Exception as e:
            pass # エラー時は下のフォールバック処理へ

        # 【仕様】エラー時のフォールバック: 各次元の中央値(Median)
        med_x = np.median([p.x for p in neighbors_pos])
        med_y = np.median([p.y for p in neighbors_pos])
        return med_x, med_y

    # --- Getters ---
    def getPos(self):
        return self._pos

    def getVel(self):
        return self._vel