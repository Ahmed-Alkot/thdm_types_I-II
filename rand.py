import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-5, 5, 100)
y = np.linspace(-5, 5, 100)

def exp(x, y):
    
    e = np.e
    return e** (-(x**2 + y**2))


def draw_plot():
    # Grid:
    # X-axis: sin_delta
    # Y-axis: beta
    X, Y = np.meshgrid(x, y)

    # Evaluate eEDM(beta, sin_delta) at every grid point
    Z = np.array([
        [exp(x_val, y_val) for x_val in x]
        for y_val in y
    ])

    fig, ax = plt.subplots(figsize=(6, 6))

    contours = plt.contour(
        X,
        Y,
        Z,
        levels=5,  
    )

    plt.clabel(contours, inline=True, fontsize=8)
 
    plt.xlabel(r"$x$")
    plt.ylabel(r"$y$")
    plt.title(r"Contour lines of $\exp(-x^2 - y^2)$")

    ax.set_aspect("equal", adjustable="box")

    plt.colorbar(contours, label="eEDM value")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # draw_plot()
    print(1j * 2j)
