import tkinter as tk
from tkinter import ttk
import networkx as nx
import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np


class HanoiGUI:

    def __init__(self, root, n=4, k=3):
        self.root = root
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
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
        # Initialize pegs
        pegs = {i: [] for i in range(self.k)}
        pegs[0] = list(range(self.n, 0, -1))

        # Capture the initial state
        self.states = [{k: v.copy() for k, v in pegs.items()}]
        self.highlighted_disks = [set()]  # no t block at initial

        # Apply moves
        for src, dst in self.moves:
            # Determine t for the source peg
            n_remaining = self.n - len(pegs[self.k - 1])
            k_current = self.k
            t = self.memo_split.get((n_remaining, k_current), 0)

            top_disks = pegs[src][-t:] if t > 0 else set()
            self.highlighted_disks.append(set(top_disks))

            # Move the disk
            disk = pegs[src].pop()
            pegs[dst].append(disk)

            # Save new state after move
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
        ttk.Button(controls, text="Show Recursion Tree", command=self.draw_hanoi_tree).grid(row=0, column=6)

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

        highlighted = self.highlighted_disks[self.current_frame] \
            if self.current_frame < len(self.highlighted_disks) else set()

        for peg in range(self.k):
            stack = state[peg]
            for level, disk in enumerate(stack):
                width = disk / (self.n + 1)
                color = self.disk_colors[disk]
                edgecolor = "red" if disk in highlighted else "black"
                linewidth = 2 if disk in highlighted else 1

                self.ax.bar(
                    peg,
                    0.8,
                    width=width,
                    bottom=level,
                    color=color,
                    edgecolor=edgecolor,
                    linewidth=linewidth
                )

        self.canvas.draw()

        self.move_label.config(
            text=f"Move: {self.current_frame} / {len(self.states)-1}"
        )


    # ----------------------------
    # Controls
    # ----------------------------

    def play(self):
        if self.playing:
            return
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
            self.after_id = self.root.after(self.speed, self.animate)  # store ID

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
    
    def on_close(self):
        # Stop animation
        self.playing = False

        # Cancel scheduled after() if exists
        if hasattr(self, "after_id"):
            try:
                self.root.after_cancel(self.after_id)
            except:
                pass

        # Destroy the Tk window
        self.root.quit()   # stops mainloop
        self.root.destroy()  # frees resources



    # --- FRAME–STEWART TREE METHODS ---
    # --- Frame–Stewart Memoization ---
    def compute_memo_split(self):
        """Compute the optimal split t for all subproblems using memoization."""
        self.memo_moves = {}
        self.memo_split = {}

        def optimal_moves(n, k):
            # Base cases
            if (n, k) in self.memo_moves:
                return self.memo_moves[(n, k)]
            if n == 0:
                return 0
            if n == 1:
                return 1
            if k == 3:
                self.memo_moves[(n, k)] = 2**n - 1
                return 2**n - 1

            # Try all possible splits t for top t disks
            best = float("inf")
            best_t = 1
            for t in range(1, n):
                cost = 2 * optimal_moves(t, k) + optimal_moves(n - t, k - 1)
                if cost < best:
                    best = cost
                    best_t = t

            self.memo_moves[(n, k)] = best
            self.memo_split[(n, k)] = best_t
            return best

        # Compute for current n and k
        optimal_moves(self.n, self.k)
        return self.memo_split

    # --- Recursion Tree Builder ---
    # Compute the recursion tree without touching the animation or GUI
    def build_hanoi_tree(self, n=None, k=None, source=0, target=None, parent=None, graph=None, label_dict=None):
        if n is None: n = self.n
        if k is None: k = self.k
        if target is None: target = k-1
        if graph is None: graph = nx.DiGraph()
        if label_dict is None: label_dict = {}

        node_id = f"{source}->{target} | n={n}, k={k}"
        graph.add_node(node_id)
        label_dict[node_id] = f"{n},{k}"

        if parent:
            graph.add_edge(parent, node_id)

        if n <= 1:
            return graph, label_dict

        t = self.memo_split.get((n, k), 1)
        aux_pegs = [p for p in range(k) if p not in (source, target)]
        temp = aux_pegs[0] if aux_pegs else target

        # Only compute recursion tree, no animation or figure code here
        if t > 0:
            self.build_hanoi_tree(t, k, source, temp, parent=node_id, graph=graph, label_dict=label_dict)
        if n - t > 0:
            self.build_hanoi_tree(n - t, k - 1, source, target, parent=node_id, graph=graph, label_dict=label_dict)
        if t > 0:
            self.build_hanoi_tree(t, k, temp, target, parent=node_id, graph=graph, label_dict=label_dict)

        return graph, label_dict

    # --- Draw the recursion tree ---
    def hierarchy_pos(self,G, root=None, width=1., vert_gap=0.2, vert_loc=0, xcenter=0.5, pos=None, parent=None):
        """
        Compute hierarchical positions for a tree.
        G : networkx.DiGraph
        root : root node
        width : horizontal space for this branch
        vert_gap : gap between levels
        vert_loc : y of root
        xcenter : center of root
        """
        if pos is None:
            pos = {root: (xcenter, vert_loc)}
        else:
            pos[root] = (xcenter, vert_loc)
        children = list(G.successors(root))
        if len(children) != 0:
            dx = width / len(children)
            nextx = xcenter - width/2 - dx/2
            for child in children:
                nextx += dx
                pos = self.hierarchy_pos(G, root=child, width=dx, vert_gap=vert_gap,
                                    vert_loc=vert_loc-vert_gap, xcenter=nextx, pos=pos, parent=root)
        return pos
    
    def draw_hanoi_tree(self):
        # Compute memoization
        self.compute_memo_split()
        # Compute recursion tree
        G, labels = self.build_hanoi_tree()

        # Use hierarchical layout
        root = list(G.nodes)[0]
        pos = self.hierarchy_pos(G, root=root, vert_gap=0.25)

        # Close all previous figures to prevent old tower figures from popping
        plt.close('all')

        # Only plot the recursion tree
        fig, ax = plt.subplots(figsize=(12, 8))
        nx.draw(
            G, pos, ax=ax,
            with_labels=True,
            labels=labels,
            node_size=1200,
            node_color="skyblue",
            font_size=10,
            font_weight='bold',
            arrows=False
        )
        ax.set_title(f"Frame–Stewart Recursion Tree for n={self.n}, k={self.k}", fontsize=14)
        ax.axis('off')
        plt.show()




# ----------------------------
# Run App
# ----------------------------

if __name__ == "__main__":
    root = tk.Tk()
    root.title("Hanoi Towers - K Columns")

    app = HanoiGUI(root, n=4, k=3)  # Change k here
    
    root.mainloop()