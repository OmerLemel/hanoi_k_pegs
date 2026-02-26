import matplotlib.pyplot as plt
import imageio
import numpy as np
import os

DISK_COLOR = {}
def init_disk_colors(n):
    global DISK_COLORS
    
    import matplotlib.pyplot as plt
    cmap = plt.cm.viridis  # choose your colormap
    
    DISK_COLORS = {
        disk: cmap(disk / (n + 1))
        for disk in range(1, n + 1)
    }
# ----------------------------
# 1. Hanoi (3 Pegs)
# ----------------------------
def hanoi_3(n, source, auxiliary, target, moves):
    if n == 1:
        moves.append((source, target))
        return
    hanoi_3(n-1, source, target, auxiliary, moves)
    moves.append((source, target))
    hanoi_3(n-1, auxiliary, source, target, moves)


# ----------------------------
# 2. Simulate Peg States
# ----------------------------

def simulate_hanoi(n, moves):
    pegs = {
        0: list(range(n, 0, -1)),
        1: [],
        2: []
    }

    states = [{k: v.copy() for k, v in pegs.items()}]

    for src, dst in moves:
        disk = pegs[src].pop()
        pegs[dst].append(disk)
        states.append({k: v.copy() for k, v in pegs.items()})

    return states


# ----------------------------
# 3. Draw State
# ----------------------------

def draw_state(state, n, ax):
    ax.clear()

    peg_positions = [0, 1, 2]
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, n + 1)

    for peg in peg_positions:
        stack = state[peg]
        for level, disk in enumerate(stack):
            width = disk / (n + 1)
            ax.bar(
                peg,
                0.8,
                width=width,
                bottom=level,
                align='center',
                color=DISK_COLORS[disk]
            )

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['A', 'B', 'C'])
    ax.set_yticks([])
    ax.set_title("Tower of Hanoi")


# ----------------------------
# 4. Create GIF (with FPS)
# ----------------------------

def create_gif(states, n, gif_name="hanoi.gif", fps=2):
    images = []
    fig, ax = plt.subplots()

    for state in states:
        draw_state(state, n, ax)
        fig.canvas.draw()

        # NEW SAFE METHOD
        image = np.asarray(fig.canvas.buffer_rgba())
        images.append(image.copy())

    plt.close(fig)

    imageio.mimsave(gif_name, images, fps=fps)
    print("GIF saved to:", os.path.abspath(gif_name))


# ----------------------------
# MANUAL VIEWER (FIXED)
# ----------------------------

def manual_view(states, n):
    fig, ax = plt.subplots()
    index = 0

    def on_key(event):
        nonlocal index

        if event.key == "right":
            index = min(index + 1, len(states) - 1)
        elif event.key == "left":
            index = max(index - 1, 0)

        draw_state(states[index], n, ax)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("key_press_event", on_key)

    draw_state(states[index], n, ax)
    ax.set_title("Use LEFT and RIGHT arrow keys")
    
    plt.show(block=True)


# ----------------------------
# 6. Run Program
# ----------------------------

if __name__ == "__main__":
    n = 6
    fps = 3               # <-- control GIF speed here
    mode = "manual"          # "gif" or "manual"
    init_disk_colors(n)

    moves = []
    hanoi_3(n, 0, 1, 2, moves)
    states = simulate_hanoi(n, moves)

    print("Total moves:", len(moves))

    if mode == "gif":
        create_gif(states, n, fps=fps)

    elif mode == "manual":
        manual_view(states, n)