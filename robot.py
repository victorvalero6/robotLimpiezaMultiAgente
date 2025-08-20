import agentpy as ap
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML, display


# ----------- Agentes -----------

class Dirt(ap.Agent):
    """Agente inmóvil que representa una casilla sucia."""
    def setup(self, env):
        self.env = env


class Robot(ap.Agent):
    """Robot que se mueve aleatoriamente."""
    def setup(self, env):
        self.env = env

    def _pos(self):
        return np.array(self.env.positions[self])

    def move_random(self):
        """Moverse a una celda vecina aleatoria (Manhattan)."""
        cur = self._pos()
        h, w = self.env.shape

        # Posibles movimientos: arriba, abajo, izq, der
        moves = [
            (cur[0] - 1, cur[1]),  # arriba
            (cur[0] + 1, cur[1]),  # abajo
            (cur[0], cur[1] - 1),  # izq
            (cur[0], cur[1] + 1)   # der
        ]

        # Filtrar los que estén dentro de la grilla
        valid_moves = [m for m in moves if 0 <= m[0] < h and 0 <= m[1] < w]

        # Escoger aleatorio
        new_pos = self.model.random.choice(valid_moves)
        self.env.move_to(self, new_pos)


# ----------- Modelo -----------

class CleaningModel(ap.Model):
    """Un robot limpia 3 'suciedades' en una grilla."""

    def setup(self):
        try:
            h, w = self.p['shape']
        except Exception:
            h, w = (8, 10)

        self.grid = ap.Grid(self, shape=(h, w))

        # Robot en (0, 0)
        self.robot = Robot(self, self.grid)
        self.grid.add_agents([self.robot], positions=[(0, 0)])

        # Suciedad inicial
        self.dirt = Dirt(self, self.grid)
        first_dirt_pos = self._random_cell(exclude={(0, 0)})
        self.grid.add_agents([self.dirt], positions=[first_dirt_pos])

        self.cleaned = 0
        self.max_cleans = 3

    def _random_cell(self, exclude=set()):
        h, w = self.grid.shape
        while True:
            pos = (self.random.randint(0, h - 1), self.random.randint(0, w - 1))
            if pos not in exclude:
                return pos

    def step(self):
        if self.cleaned >= self.max_cleans:
            self.stop()
            return

        robot_pos = tuple(self.grid.positions[self.robot])
        dirt_exists = hasattr(self, 'dirt') and self.dirt in self.grid.positions

        if dirt_exists and robot_pos == tuple(self.grid.positions[self.dirt]):
            # Limpieza
            self.grid.remove_agents([self.dirt])
            self.cleaned += 1

            if self.cleaned >= self.max_cleans:
                self.stop()
                return

            # Nueva suciedad en otra celda
            self.dirt = Dirt(self, self.grid)
            new_pos = self._random_cell(exclude={robot_pos})
            self.grid.add_agents([self.dirt], positions=[new_pos])
        else:
            # Movimiento aleatorio
            self.robot.move_random()


# ----------- Visualización -----------

def my_plot(model, ax):
    import matplotlib.patches as patches
    ax.clear()
    h, w = model.grid.shape
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_aspect('equal', adjustable='box')

    rect_border = patches.Rectangle((-0.5, -0.5), w, h, fill=False, linewidth=1.0)
    ax.add_patch(rect_border)

    if hasattr(model, 'dirt') and model.dirt in model.grid.positions:
        r, c = model.grid.positions[model.dirt]
        dirt_rect = patches.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                      facecolor='0.5', edgecolor='0.5')
        ax.add_patch(dirt_rect)

    r, c = model.grid.positions[model.robot]
    robot_rect = patches.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                   facecolor='0.0', edgecolor='0.0')
    ax.add_patch(robot_rect)

    ax.set_xticks(np.arange(0, w, 1))
    ax.set_yticks(np.arange(0, h, 1))
    ax.set_title(f"Limpiezas: {model.cleaned}/{model.max_cleans}")
    return robot_rect


# ----------- Ejecutar -----------

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(5, 5))
    params = {'shape': (4, 5), 'steps': 200}
    model = CleaningModel(params)
    anim = ap.animate(model, fig, ax, my_plot)
    display(HTML(anim.to_jshtml()))
