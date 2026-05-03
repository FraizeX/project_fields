"""Embedded matplotlib canvas for the live training loss curve."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


class LossChart(FigureCanvasQTAgg):
    def __init__(self):
        fig = Figure(figsize=(6, 3))
        super().__init__(fig)
        self.ax = fig.add_subplot(111)
        self.ax.set_xlabel("Epoch")
        self.ax.set_ylabel("Loss (MSE)")

    def update_losses(self, losses: list[float]) -> None:
        self.ax.cla()
        self.ax.plot(range(1, len(losses) + 1), losses, marker="o")
        self.ax.set_xlabel("Epoch")
        self.ax.set_ylabel("Loss (MSE)")
        self.draw_idle()
