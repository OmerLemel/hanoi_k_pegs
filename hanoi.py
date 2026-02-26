import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np


class HanoiGUI:

    def __init__(self, root, n=4, k=3):
        self.root = root
        self.n = n
        self.k = k
        

        self.moves = []
        self.states = []
        self.memo_moves = {}
        self.memo_split = {}
        self.memo_sequences = {}
        self.current_frame = 0
        self.playing = False
        self.speed = 500  # milliseconds

        self.disk_colors = {}
        self.init_colors()

        self.generate_solution()
        self.simulate_states()

        self.setup_ui()
        self.draw_state(self.states[0])


    # ----------------------------
    # Color Initialization
    # ----------------------------

    def init_colors(self):
        cmap = plt.cm.viridis
        self.disk_colors = {
            disk: cmap(disk / (self.n + 1))
            for disk in range(1, self.n + 1)
        }


    # ----------------------------
    # Hanoi Algorithms
    # ----------------------------

    def hanoi_3(self, n, source, auxiliary, target):
        if n == 1:
            self.moves.append((source, target))
            return
        self.hanoi_3(n - 1, source, target, auxiliary)
        self.moves.append((source, target))
        self.hanoi_3(n - 1, auxiliary, source, target)

    
    def optimal_moves(self, n, k):
        if (n, k) in self.memo_moves:
            return self.memo_moves[(n, k)]

        if n == 0:
            return 0
        if n == 1:
            return 1
        if k == 3:
            return 2**n - 1

        best = float("inf")
        best_t = None

        for t in range(1, n):
            cost = (
                2 * self.optimal_moves(t, k)
                + self.optimal_moves(n - t, k - 1)
            )

            if cost < best:
                best = cost
                best_t = t

        self.memo_moves[(n, k)] = best
        self.memo_split[(n, k)] = best_t
        return best


    def hanoi_k(self, n, source, target, pegs):

        if n == 0:
            return []

        if n == 1:
            return [(source, target)]

        k = len(pegs)

        # Canonical key (relative peg positions)
        key = (n, k, source, target, tuple(pegs))

        if key in self.memo_sequences:
            return self.memo_sequences[key]

        # 3-peg case
        if k == 3:
            aux = [p for p in pegs if p not in (source, target)][0]
            moves = []
            self._hanoi_3_internal(n, source, aux, target, moves)
            self.memo_sequences[key] = moves
            return moves

        # Optimal split
        t = self.memo_split[(n, k)]

        aux_pegs = [p for p in pegs if p not in (source, target)]
        temp = aux_pegs[0]

        # Step 1
        moves1 = self.hanoi_k(t, source, temp, pegs)

        # Step 2 (remove temp peg)
        reduced_pegs = [p for p in pegs if p != temp]
        moves2 = self.hanoi_k(n - t, source, target, reduced_pegs)

        # Step 3
        moves3 = self.hanoi_k(t, temp, target, pegs)

        moves = moves1 + moves2 + moves3

        self.memo_sequences[key] = moves
        return moves

    def _hanoi_3_internal(self, n, source, auxiliary, target, moves):
        if n == 1:
            moves.append((source, target))
            return
        self._hanoi_3_internal(n-1, source, target, auxiliary, moves)
        moves.append((source, target))
        self._hanoi_3_internal(n-1, auxiliary, source, target, moves)
    
    def generate_solution(self):

        self.memo_moves.clear()
        self.memo_split.clear()
        self.memo_sequences.clear()

        pegs = list(range(self.k))

        # Compute optimal splits first
        self.optimal_moves(self.n, self.k)

        # Generate move sequence using caching
        self.moves = self.hanoi_k(self.n, 0, self.k - 1, pegs)

        print("Total optimal moves:", len(self.moves))

    # ----------------------------
    # Simulation
    # ----------------------------

    def simulate_states(self):
        pegs = {i: [] for i in range(self.k)}
        pegs[0] = list(range(self.n, 0, -1))

        self.states = [{k: v.copy() for k, v in pegs.items()}]

        for src, dst in self.moves:
            disk = pegs[src].pop()
            pegs[dst].append(disk)
            self.states.append({k: v.copy() for k, v in pegs.items()})


    # ----------------------------
    # UI Setup
    # ----------------------------

    def setup_ui(self):

        self.fig, self.ax = plt.subplots(figsize=(8, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack()

        controls = tk.Frame(self.root)
        controls.pack(pady=5)

        ttk.Button(controls, text="Play", command=self.play).grid(row=0, column=0)
        ttk.Button(controls, text="Pause", command=self.pause).grid(row=0, column=1)
        ttk.Button(controls, text="Step +", command=self.step_forward).grid(row=0, column=2)
        ttk.Button(controls, text="Step -", command=self.step_backward).grid(row=0, column=3)

        ttk.Label(controls, text="Speed (ms)").grid(row=0, column=4)
        self.speed_slider = ttk.Scale(
            controls,
            from_=50,
            to=1000,
            orient="horizontal",
            command=self.update_speed
        )
        self.speed_slider.set(self.speed)
        self.speed_slider.grid(row=0, column=5)

        # Move Counter
        self.move_label = ttk.Label(self.root, text="")
        self.move_label.pack()

        # Restart Controls
        restart_frame = tk.Frame(self.root)
        restart_frame.pack(pady=5)

        ttk.Label(restart_frame, text="Disks (n):").grid(row=0, column=0)
        self.n_entry = ttk.Entry(restart_frame, width=5)
        self.n_entry.insert(0, str(self.n))
        self.n_entry.grid(row=0, column=1)

        ttk.Label(restart_frame, text="Pegs (k):").grid(row=0, column=2)
        self.k_entry = ttk.Entry(restart_frame, width=5)
        self.k_entry.insert(0, str(self.k))
        self.k_entry.grid(row=0, column=3)

        ttk.Button(restart_frame, text="Restart", command=self.restart).grid(row=0, column=4)


    # ----------------------------
    # Drawing
    # ----------------------------

    def draw_state(self, state):

        self.ax.clear()
        self.ax.set_xlim(-0.5, self.k - 0.5)
        self.ax.set_ylim(0, self.n + 1)
        self.ax.set_xticks(range(self.k))
        self.ax.set_yticks([])

        for peg in range(self.k):
            stack = state[peg]
            for level, disk in enumerate(stack):
                width = disk / (self.n + 1)
                self.ax.bar(
                    peg,
                    0.8,
                    width=width,
                    bottom=level,
                    color=self.disk_colors[disk]
                )

        self.canvas.draw()
        self.move_label.config(
        text=f"Move: {self.current_frame} / {len(self.states)-1}"
        )


    # ----------------------------
    # Controls
    # ----------------------------

    def play(self):
        self.playing = True
        self.animate()

    def pause(self):
        self.playing = False

    def animate(self):
        if not self.playing:
            return

        if self.current_frame < len(self.states) - 1:
            self.current_frame += 1
            self.draw_state(self.states[self.current_frame])
            self.root.after(self.speed, self.animate)

    def step_forward(self):
        if self.current_frame < len(self.states) - 1:
            self.current_frame += 1
            self.draw_state(self.states[self.current_frame])

    def step_backward(self):
        if self.current_frame > 0:
            self.current_frame -= 1
            self.draw_state(self.states[self.current_frame])

    def update_speed(self, val):
        self.speed = int(float(val))

    def restart(self):
        try:
            new_n = int(self.n_entry.get())
            new_k = int(self.k_entry.get())

            if new_k < 3:
                return

            self.pause()

            self.n = new_n
            self.k = new_k
            self.current_frame = 0

            self.init_colors()

            self.generate_solution()
            self.simulate_states()

            self.draw_state(self.states[0])

        except ValueError:
            pass
# ----------------------------
# Run App
# ----------------------------

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Hanoi Towers - K Columns")

    app = HanoiGUI(root, n=10, k=5)  # Change k here

    root.mainloop()