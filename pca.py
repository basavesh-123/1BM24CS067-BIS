
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# Grid dimensions
ROWS = 15
COLS = 15

# Cell states
FREE = 0
OBSTACLE = 1

# Initialize grid
grid = [[FREE for c in range(COLS)]
        for r in range(ROWS)]

# Define obstacles
obstacles = [
    (2, 2), (2, 3), (2, 4),
    (3, 4), (4, 4), (5, 4),
    (6, 4), (7, 4), (8, 4),
    (8, 5), (8, 6), (8, 7),
    (5, 8), (6, 8), (7, 8),
    (3, 10), (4, 10), (5, 10),
    (10, 10), (11, 10), (12, 10)
]

for r, c in obstacles:
    grid[r][c] = OBSTACLE

# Start and goal
start = (0, 0)
goal = (14, 14)

# Distance matrix
distance = [[-1 for c in range(COLS)]
            for r in range(ROWS)]

distance[start[0]][start[1]] = 0

# Movement directions
directions = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
]


# Cellular automata update rule
def update_cell(cell):

    r, c = cell

    if grid[r][c] == OBSTACLE:
        return None

    if distance[r][c] != -1:
        return None

    for dr, dc in directions:

        nr = r + dr
        nc = c + dc

        if 0 <= nr < ROWS and 0 <= nc < COLS:

            if distance[nr][nc] >= 0:

                return (r, c, distance[nr][nc] + 1)

    return None


# Parallel cellular automata
def parallel_CA():

    iteration = 0

    while distance[goal[0]][goal[1]] == -1:

        cells = []

        for r in range(ROWS):
            for c in range(COLS):

                if (grid[r][c] == FREE and
                    distance[r][c] == -1):

                    cells.append((r, c))

        # Parallel processing
        with ThreadPoolExecutor() as executor:

            results = list(
                executor.map(update_cell, cells)
            )

        # Collect updates
        updates = []

        for result in results:
            if result is not None:
                updates.append(result)

        # No path available
        if not updates:
            print("No path found!")
            return False

        # Simultaneous state update
        for r, c, d in updates:
            distance[r][c] = d

        iteration += 1

        print("Iteration:", iteration)

    print("\nGoal reached!")
    print("Total iterations:", iteration)

    return True


# Path reconstruction
def reconstruct_path():

    path = []
    current = goal

    path.append(current)

    while current != start:

        r, c = current
        current_distance = distance[r][c]

        found = False

        for dr, dc in directions:

            nr = r + dr
            nc = c + dc

            if 0 <= nr < ROWS and 0 <= nc < COLS:

                if distance[nr][nc] == current_distance - 1:

                    current = (nr, nc)
                    path.append(current)
                    found = True
                    break

        if not found:
            return []

    path.reverse()

    return path


# Execute algorithm
if parallel_CA():

    path = reconstruct_path()

    print("\nRobot Path:")
    print(path)

    print("\nPath Length:", len(path) - 1)

    # Visualization
    plt.figure(figsize=(8, 8))

    for r in range(ROWS):
        for c in range(COLS):

            if (r, c) == start:
                color = "green"

            elif (r, c) == goal:
                color = "red"

            elif grid[r][c] == OBSTACLE:
                color = "black"

            elif (r, c) in path:
                color = "yellow"

            else:
                color = "white"

            plt.fill(
                [c, c+1, c+1, c],
                [r, r, r+1, r+1],
                color=color,
                edgecolor="gray"
            )

    plt.xlim(0, COLS)
    plt.ylim(ROWS, 0)

    plt.xticks(range(COLS+1))
    plt.yticks(range(ROWS+1))

    plt.grid(True)

    plt.title("Parallel Cellular Automata Robot Path Planning")

    plt.xlabel("X Position")
    plt.ylabel("Y Position")

    plt.show()
